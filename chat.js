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

/**
 * Sends a chat message with retries and automatic fallback to backup Gemini models on 503/429 spikes.
 */
async function sendWithFallback({ ai, getChat, setChat, primaryModel, message }) {
    try {
        const response = await chatCaller.call(() => getChat().sendMessage({ message }));
        return response;
    } catch (error) {
        if (!isTransientOverloadError(error)) {
            throw error;
        }

        const backups = FALLBACK_CHAT_MODELS.filter((model) => model !== primaryModel);
        let lastError = error;

        for (const fallbackModel of backups) {
            try {
                const fallbackChat = ai.chats.create({
                    model: fallbackModel,
                    history: getChat().getHistory(true),
                    config: {
                        systemInstruction: SYSTEM_INSTRUCTION,
                    },
                });
                const response = await fallbackChat.sendMessage({ message });
                setChat(fallbackChat);
                return response;
            } catch (fallbackError) {
                lastError = fallbackError;
                if (!isTransientOverloadError(fallbackError)) {
                    throw fallbackError;
                }
            }
        }

        throw lastError;
    }
}

/**
 * Retrieves top-k chunks from MongoDB Atlas and asks Gemini to answer using that context.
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
}) {
    const results = await vectorStore.similaritySearchWithScore(question, topK);
    if (results.length === 0) {
        const reason = await diagnoseEmptyResults(collection, indexName);
        return { answer: reason, sources: [] };
    }

    const context = formatRetrievedContext(results);
    const response = await sendWithFallback({
        ai,
        getChat,
        setChat,
        primaryModel,
        message: `Context:\n${context}\n\nQuestion: ${question}`,
    });

    return {
        answer: response.text ?? '',
        sources: results,
    };
}

function formatSourcesSummary(sources) {
    if (sources.length === 0) {
        return '';
    }
    const pages = [
        ...new Set(
            sources
                .map(([doc]) => doc.metadata?.loc?.pageNumber)
                .filter((page) => page !== undefined),
        ),
    ];
    return pages.length > 0 ? `\nSources: page(s) ${pages.join(', ')}` : '';
}

async function runChatCli(initialQuestion) {
    const config = getRagConfig();
    const embeddings = new GeminiEmbeddings({
        apiKey: config.apiKey,
        model: config.embeddingModel,
    });
    const ai = new GoogleGenAI({ apiKey: config.apiKey });
    let chat = ai.chats.create({
        model: config.chatModel,
        config: {
            systemInstruction: SYSTEM_INSTRUCTION,
        },
    });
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
            const { answer, sources } = await answerQuestion({
                question: initialQuestion,
                vectorStore,
                collection,
                indexName: config.indexName,
                ai,
                getChat,
                setChat,
                primaryModel: config.chatModel,
            });
            console.log(`${answer}${formatSourcesSummary(sources)}`);
            return;
        }

        const rl = createInterface({ input, output });
        console.log('RAG chat ready. Ask a question about your PDF (type "exit" to quit).\n');

        try {
            while (true) {
                let line;
                try {
                    line = await rl.question('You: ');
                } catch {
                    break;
                }

                const question = line.trim();
                if (!question) {
                    continue;
                }
                if (question.toLowerCase() === 'exit' || question.toLowerCase() === 'quit') {
                    break;
                }

                try {
                    const { answer, sources } = await answerQuestion({
                        question,
                        vectorStore,
                        collection,
                        indexName: config.indexName,
                        ai,
                        getChat,
                        setChat,
                        primaryModel: config.chatModel,
                    });
                    console.log(`\nAssistant: ${answer}${formatSourcesSummary(sources)}\n`);
                } catch (error) {
                    console.error(`\nError answering question: ${error.message}\n`);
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
