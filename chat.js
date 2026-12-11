import path from 'node:path';
import { stdin as input, stdout as output } from 'node:process';
import { createInterface } from 'node:readline/promises';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';
import { AsyncCaller } from '@langchain/core/utils/async_caller';
import { MongoDBAtlasVectorSearch } from '@langchain/mongodb';
import { MongoClient } from 'mongodb';
import { GeminiEmbeddings, getRagConfig } from './indexing.js';

const FALLBACK_CHAT_MODELS = ['gemini-3.8-flash', 'gemini-2.5-flash'];
const chatCaller = new AsyncCaller({ maxRetries: 2 });

const SYSTEM_INSTRUCTION = [
    'You are a helpful AI assistant answering questions strictly based on the retrieved PDF context.',
    'If the retrieved context does not contain the answer, state clearly that you could not find it in the document.',
    'Cite the source page numbers from the context when answering.',
].join(' ');

const useColor = Boolean(output.isTTY && !process.env.NO_COLOR);
const ansi = (code, text) => (useColor ? `\x1b[${code}m${text}\x1b[0m` : text);
const style = {
    bold: (text) => ansi('1', text),
    dim: (text) => ansi('2', text),
    cyan: (text) => ansi('36', text),
    green: (text) => ansi('32', text),
    yellow: (text) => ansi('33', text),
    red: (text) => ansi('31', text),
};

/**
 * Formats retrieved documents and scores into a readable context block for the LLM.
 */
function formatRetrievedContext(results) {
    return results
        .map(([doc, score], idx) => {
            const page = doc.metadata?.loc?.pageNumber ?? 'unknown';
            return `[Excerpt ${idx + 1} | Page ${page} | Score ${score.toFixed(4)}]\n${doc.pageContent}`;
        })
        .join('\n\n');
}

/**
 * Checks Atlas Search index readiness when vector search returns zero results.
 */
async function diagnoseEmptyResults(collection, indexName) {
    try {
        const indexes = await collection.listSearchIndexes(indexName).toArray();
        if (indexes.length === 0) {
            return `Vector search index "${indexName}" was not found on this collection yet.`;
        }
        const index = indexes[0];
        if (index.queryable === false || (index.status && index.status !== 'READY')) {
            return `Vector search index "${indexName}" is currently "${index.status ?? 'BUILDING'}" (not ready yet). Try again in a moment.`;
        }
    } catch {
        // Ignore index inspection errors and return generic no-match message below.
    }
    return 'No matching excerpts were found in the indexed documents.';
}

function isTransientOverloadError(error) {
    return error?.status === 503 || error?.status === 429;
}

async function consumeResponseStream(stream, onToken) {
    let text = '';
    let usageMetadata = null;
    let modelVersion = '';

    for await (const chunk of stream) {
        if (chunk.usageMetadata) {
            usageMetadata = chunk.usageMetadata;
        }
        if (chunk.modelVersion) {
            modelVersion = chunk.modelVersion;
        }
        const delta = chunk.text ?? '';
        if (delta) {
            text += delta;
            onToken?.(delta);
        }
    }

    return { text, usageMetadata, modelVersion };
}

/**
 * Streams a chat message with retries and automatic fallback to backup Gemini models on 503/429 spikes.
 */
async function sendStreamWithFallback({
    ai,
    getChat,
    setChat,
    primaryModel,
    message,
    onToken,
}) {
    let streamedChars = 0;
    const trackToken = (delta) => {
        streamedChars += delta.length;
        onToken?.(delta);
    };

    try {
        const stream = await chatCaller.call(() => getChat().sendMessageStream({ message }));
        const result = await consumeResponseStream(stream, trackToken);
        return {
            ...result,
            modelUsed: result.modelVersion || primaryModel,
        };
    } catch (error) {
        if (streamedChars > 0 || !isTransientOverloadError(error)) {
            throw error;
        }

        const backups = FALLBACK_CHAT_MODELS.filter((model) => model !== primaryModel);
        let lastError = error;

        for (const fallbackModel of backups) {
            let fallbackChars = 0;
            try {
                const fallbackChat = ai.chats.create({
                    model: fallbackModel,
                    history: getChat().getHistory(true),
                    config: {
                        systemInstruction: SYSTEM_INSTRUCTION,
                    },
                });
                const stream = await fallbackChat.sendMessageStream({ message });
                const result = await consumeResponseStream(stream, (delta) => {
                    fallbackChars += delta.length;
                    onToken?.(delta);
                });
                setChat(fallbackChat);
                return {
                    ...result,
                    modelUsed: result.modelVersion || fallbackModel,
                };
            } catch (fallbackError) {
                lastError = fallbackError;
                if (fallbackChars > 0 || !isTransientOverloadError(fallbackError)) {
                    throw fallbackError;
                }
            }
        }

        throw lastError;
    }
}

/**
 * Retrieves top-k chunks from MongoDB Atlas and streams Gemini's answer using that context.
 */
export async function answerQuestion({
    question,
    vectorStore,
    collection,
    indexName,
    ai,
    getChat,
    setChat,
    primaryModel,
    topK = 4,
    onToken,
}) {
    const startedAt = performance.now();
    const results = await vectorStore.similaritySearchWithScore(question, topK);

    if (results.length === 0) {
        const reason = await diagnoseEmptyResults(collection, indexName);
        return {
            answer: reason,
            sources: [],
            modelUsed: primaryModel,
            usageMetadata: null,
            durationMs: performance.now() - startedAt,
        };
    }

    const context = formatRetrievedContext(results);
    const { text, modelUsed, usageMetadata } = await sendStreamWithFallback({
        ai,
        getChat,
        setChat,
        primaryModel,
        message: `Context:\n${context}\n\nQuestion: ${question}`,
        onToken,
    });

    return {
        answer: text,
        sources: results,
        modelUsed,
        usageMetadata,
        durationMs: performance.now() - startedAt,
    };
}

function collapsePreview(text, maxLength = 110) {
    const normalized = text.replace(/\s+/g, ' ').trim();
    if (normalized.length <= maxLength) {
        return normalized;
    }
    return `${normalized.slice(0, maxLength - 3).trimEnd()}...`;
}

function formatSourcesBlock(sources) {
    if (sources.length === 0) {
        return '';
    }

    const lines = sources.map(([doc, score], idx) => {
        const page = doc.metadata?.loc?.pageNumber ?? '?';
        const similarity = `${(score * 100).toFixed(1)}%`;
        const preview = collapsePreview(doc.pageContent);
        return `  [${idx + 1}] Page ${page} (${similarity}) - "${preview}"`;
    });

    return `${style.bold('Sources:')}\n${style.dim(lines.join('\n'))}`;
}

function formatMetaLine({ modelUsed, durationMs, sourcesCount, usageMetadata }) {
    const parts = [
        `Model: ${modelUsed}`,
        `Time: ${(durationMs / 1000).toFixed(2)}s`,
        `Chunks: ${sourcesCount}`,
    ];

    if (usageMetadata?.totalTokenCount !== undefined) {
        const prompt = usageMetadata.promptTokenCount ?? 0;
        const outputTokens = usageMetadata.candidatesTokenCount ?? 0;
        parts.push(`Tokens: ${usageMetadata.totalTokenCount} (${prompt} in / ${outputTokens} out)`);
    }

    return style.dim(parts.join(' | '));
}

function printFullSources(sources) {
    if (sources.length === 0) {
        console.log(style.yellow('\nNo sources from a previous answer yet.\n'));
        return;
    }

    console.log(`\n${style.bold('Last Retrieved Excerpts:')}`);
    for (const [idx, [doc, score]] of sources.entries()) {
        const page = doc.metadata?.loc?.pageNumber ?? '?';
        const header = `[${idx + 1}] Page ${page} | Score ${(score * 100).toFixed(1)}%`;
        console.log(`\n${style.cyan(header)}`);
        console.log(doc.pageContent.trim());
    }
    console.log('');
}

function printHistory(historyEntries) {
    if (historyEntries.length === 0) {
        console.log(style.yellow('\nNo questions asked in this session yet.\n'));
        return;
    }

    console.log(`\n${style.bold('Session History:')}`);
    for (const [idx, entry] of historyEntries.entries()) {
        console.log(`  ${idx + 1}. ${style.cyan(entry.question)}`);
        console.log(`     ${style.dim(collapsePreview(entry.answer, 120))}`);
    }
    console.log('');
}

function printHelp({ config, topK }) {
    console.log(`
${style.bold('Commands:')}
  ${style.cyan('/sources')}     Show full retrieved PDF excerpts for the last answer
  ${style.cyan('/topk <n>')}    Set number of retrieved chunks (1-20, current: ${topK})
  ${style.cyan('/history')}     Show questions and answers from this session
  ${style.cyan('/clear')}       Reset conversation memory
  ${style.cyan('/help')}        Show this help menu
  ${style.cyan('exit')}         Quit the chat

${style.dim(`Config: ${config.dbName}.${config.collectionName} (${config.indexName}) | Model: ${config.chatModel}`)}
`);
}

function createChatSession(ai, model) {
    return ai.chats.create({
        model,
        config: {
            systemInstruction: SYSTEM_INSTRUCTION,
        },
    });
}

async function askAndRender({
    question,
    vectorStore,
    collection,
    config,
    ai,
    getChat,
    setChat,
    topK,
    prefix = '',
}) {
    let headerPrinted = false;
    const ensureHeader = () => {
        if (!headerPrinted) {
            if (useColor) {
                output.write('\r\x1b[K');
            }
            output.write(prefix);
            headerPrinted = true;
        }
    };

    if (useColor) {
        output.write(style.dim('Searching MongoDB & generating answer...'));
    }

    const result = await answerQuestion({
        question,
        vectorStore,
        collection,
        indexName: config.indexName,
        ai,
        getChat,
        setChat,
        primaryModel: config.chatModel,
        topK,
        onToken: (delta) => {
            ensureHeader();
            output.write(delta);
        },
    });

    if (!headerPrinted) {
        ensureHeader();
        output.write(result.answer);
    }
    output.write('\n');

    const sourcesBlock = formatSourcesBlock(result.sources);
    if (sourcesBlock) {
        console.log(`\n${sourcesBlock}`);
    }
    console.log(`\n${formatMetaLine({
        modelUsed: result.modelUsed,
        durationMs: result.durationMs,
        sourcesCount: result.sources.length,
        usageMetadata: result.usageMetadata,
    })}\n`);

    return result;
}

function handleSlashCommand(commandLine, state) {
    const [cmd, arg] = commandLine.split(/\s+/, 2);

    switch (cmd.toLowerCase()) {
        case '/help':
            printHelp({ config: state.config, topK: state.topK });
            return true;
        case '/sources':
            printFullSources(state.lastSources);
            return true;
        case '/history':
            printHistory(state.history);
            return true;
        case '/clear':
            state.setChat(createChatSession(state.ai, state.config.chatModel));
            state.history.length = 0;
            state.lastSources = [];
            console.log(style.green('\nConversation memory cleared.\n'));
            return true;
        case '/topk': {
            const parsed = Number.parseInt(arg ?? '', 10);
            if (!Number.isInteger(parsed) || parsed < 1 || parsed > 20) {
                console.log(style.yellow('\nUsage: /topk <number between 1 and 20>\n'));
                return true;
            }
            state.topK = parsed;
            console.log(style.green(`\nRetrieved chunk count (topK) set to ${state.topK}.\n`));
            return true;
        }
        default:
            console.log(style.yellow(`\nUnknown command "${cmd}". Type /help for available commands.\n`));
            return true;
    }
}

async function nextInputLine(rl, lineIterator, promptText) {
    if (input.isTTY) {
        return rl.question(promptText);
    }
    output.write(promptText);
    const { value, done } = await lineIterator.next();
    return done ? null : value;
}

async function runChatCli(initialQuestion) {
    const config = getRagConfig();
    const embeddings = new GeminiEmbeddings({
        apiKey: config.apiKey,
        model: config.embeddingModel,
    });
    const ai = new GoogleGenAI({ apiKey: config.apiKey });
    let chat = createChatSession(ai, config.chatModel);
    const getChat = () => chat;
    const setChat = (nextChat) => {
        chat = nextChat;
    };

    const client = new MongoClient(config.mongoUri);
    await client.connect();

    try {
        const collection = client.db(config.dbName).collection(config.collectionName);
        const vectorStore = new MongoDBAtlasVectorSearch(embeddings, {
            collection,
            indexName: config.indexName,
            textKey: 'text',
            embeddingKey: 'embedding',
        });

        if (initialQuestion) {
            await askAndRender({
                question: initialQuestion,
                vectorStore,
                collection,
                config,
                ai,
                getChat,
                setChat,
                topK: 4,
            });
            return;
        }

        const rl = createInterface({ input, output });
        const lineIterator = input.isTTY ? null : rl[Symbol.asyncIterator]();
        const state = {
            config,
            ai,
            setChat,
            topK: 4,
            lastSources: [],
            history: [],
        };

        console.log(style.bold('\nRAG Chat Ready'));
        console.log(
            style.dim(
                `Target: ${config.dbName}.${config.collectionName} (${config.indexName}) | Model: ${config.chatModel} | TopK: ${state.topK}`,
            ),
        );
        console.log(style.dim('Type /help for commands or "exit" to quit.\n'));

        try {
            while (true) {
                let line;
                try {
                    line = await nextInputLine(rl, lineIterator, `${style.cyan('You:')} `);
                } catch {
                    break;
                }
                if (line === null) {
                    break;
                }

                const question = line.trim();
                if (!question) {
                    continue;
                }
                if (question.toLowerCase() === 'exit' || question.toLowerCase() === 'quit') {
                    break;
                }
                if (question.startsWith('/')) {
                    handleSlashCommand(question, state);
                    continue;
                }

                try {
                    const result = await askAndRender({
                        question,
                        vectorStore,
                        collection,
                        config,
                        ai,
                        getChat,
                        setChat,
                        topK: state.topK,
                        prefix: `\n${style.green('Assistant:')} `,
                    });
                    state.lastSources = result.sources;
                    state.history.push({ question, answer: result.answer });
                } catch (error) {
                    if (useColor) {
                        output.write('\r\x1b[K');
                    }
                    console.error(style.red(`\nError answering question: ${error.message}\n`));
                }
            }
        } finally {
            rl.close();
        }
    } finally {
        await client.close();
    }
}

const currentFilePath = fileURLToPath(import.meta.url);
const entryFilePath = process.argv[1] ? path.resolve(process.argv[1]) : '';
const isMain =
    process.platform === 'win32'
        ? entryFilePath.toLowerCase() === currentFilePath.toLowerCase()
        : entryFilePath === currentFilePath;

if (isMain) {
    const cliQuestion = process.argv.slice(2).join(' ').trim();
    await runChatCli(cliQuestion);
}
