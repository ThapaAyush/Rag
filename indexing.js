import 'dotenv/config';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { Embeddings } from '@langchain/core/embeddings';
import { MongoDBAtlasVectorSearch } from '@langchain/mongodb';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { MongoClient } from 'mongodb';

const GEMINI_EMBEDDING_MODEL = 'gemini-embedding-001';
const GEMINI_EMBEDDING_DIMENSIONS = 3072;
const GEMINI_EMBED_BATCH_LIMIT = 100;
const DEFAULT_GEMINI_CHAT_MODEL = 'gemini-4-hydrogen';

/**
 * Loads and validates shared Gemini + MongoDB RAG configuration from environment variables.
 */
export function getRagConfig() {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
        throw new Error('Missing GEMINI_API_KEY in environment variables.');
    }

    const mongoUri = process.env.MONGODB_ATLAS_URI;
    if (!mongoUri) {
        throw new Error('Missing MONGODB_ATLAS_URI in environment variables.');
    }

    return {
        apiKey,
        mongoUri,
        dbName: process.env.MONGODB_DB_NAME || 'rag',
        collectionName: process.env.MONGODB_COLLECTION_NAME || 'documents',
        indexName: process.env.MONGODB_INDEX_NAME || 'vector_index',
        embeddingModel: GEMINI_EMBEDDING_MODEL,
        chatModel: process.env.GEMINI_CHAT_MODEL || DEFAULT_GEMINI_CHAT_MODEL,
    };
}

/**
 * LangChain Embeddings adapter powered by the official @google/genai SDK.
 */
export class GeminiEmbeddings extends Embeddings {
    constructor({ apiKey, model = GEMINI_EMBEDDING_MODEL, ...params } = {}) {
        super(params);
        if (!apiKey) {
            throw new Error('GEMINI_API_KEY is required to initialize GeminiEmbeddings.');
        }
        this.client = new GoogleGenAI({ apiKey });
        this.model = model;
    }

    async embedDocuments(texts) {
        if (texts.length === 0) {
            return [];
        }

        const vectors = [];
        for (let i = 0; i < texts.length; i += GEMINI_EMBED_BATCH_LIMIT) {
            const batch = texts.slice(i, i + GEMINI_EMBED_BATCH_LIMIT);
            const response = await this.caller.call(() =>
                this.client.models.embedContent({
                    model: this.model,
                    contents: batch,
                    config: {
                        taskType: 'RETRIEVAL_DOCUMENT',
                    },
                }),
            );

            for (const item of response.embeddings ?? []) {
                if (!item.values) {
                    throw new Error('Gemini embedContent returned an embedding without values.');
                }
                vectors.push(item.values);
            }
        }

        if (vectors.length !== texts.length) {
            throw new Error(
                `Expected ${texts.length} embeddings from Gemini, received ${vectors.length}.`,
            );
        }

        return vectors;
    }

    async embedQuery(text) {
        const response = await this.caller.call(() =>
            this.client.models.embedContent({
                model: this.model,
                contents: text,
                config: {
                    taskType: 'RETRIEVAL_QUERY',
                },
            }),
        );

        const values = response.embeddings?.[0]?.values;
        if (!values) {
            throw new Error('Gemini embedContent returned no embedding values for query.');
        }

        return values;
    }
}

/**
 * Ensures an Atlas Vector Search index exists for the target collection.
 */
async function ensureVectorSearchIndex(collection, indexName, numDimensions) {
    try {
        const existing = await collection.listSearchIndexes(indexName).toArray();
        if (existing.length > 0) {
            return;
        }

        await collection.createSearchIndex({
            name: indexName,
            type: 'vectorSearch',
            definition: {
                fields: [
                    {
                        type: 'vector',
                        path: 'embedding',
                        numDimensions,
                        similarity: 'cosine',
                    },
                ],
            },
        });
        console.log(`Created MongoDB vector search index "${indexName}".`);
    } catch (error) {
        console.warn(
            `Skipped creating vector search index "${indexName}": ${error.message}`,
        );
    }
}

/**
 * Loads a PDF file, splits it into chunks, and indexes them into MongoDB Atlas using Gemini embeddings.
 */
export async function generateVectorEmbeddingsForFile(filepath) {
    const {
        apiKey,
        mongoUri,
        dbName,
        collectionName,
        indexName,
        embeddingModel,
    } = getRagConfig();

    const loader = new PDFLoader(filepath);
    const rawDocuments = await loader.load();

    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 1000,
        chunkOverlap: 200,
    });
    const documents = (await splitter.splitDocuments(rawDocuments)).filter(
        (doc) => doc.pageContent.trim().length > 0,
    );

    const embeddings = new GeminiEmbeddings({
        apiKey,
        model: embeddingModel,
    });

    const client = new MongoClient(mongoUri);
    await client.connect();

    try {
        const collection = client.db(dbName).collection(collectionName);
        await MongoDBAtlasVectorSearch.fromDocuments(documents, embeddings, {
            collection,
            indexName,
            textKey: 'text',
            embeddingKey: 'embedding',
        });
        await ensureVectorSearchIndex(collection, indexName, GEMINI_EMBEDDING_DIMENSIONS);
        console.log(`All ${documents.length} document chunks are indexed into MongoDB.`);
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
    const defaultPdfPath = fileURLToPath(new URL('./project.pdf', import.meta.url));
    await generateVectorEmbeddingsForFile(defaultPdfPath);
}
