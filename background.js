// background.js

let aiEngineReady = false;
let aiEngineFatalError = null;
let creatingDocument = null;
let engineBooting = null;

let imageQueue = [];
let isProcessing = false;
let jobWatchdog = null;

const MAX_BOOT_RETRIES = 40;       // 40 * 250ms = 10s max wait for engine boot
const JOB_TIMEOUT_MS = 20000;      // safety net: never wait more than 20s for one image

// Helper to ping the AI engine safely. Returns 'ready' | 'failed' | 'pending'
function pingEngine() {
    return new Promise(resolve => {
        chrome.runtime.sendMessage({ type: 'BOOT_AI_ENGINE' }, (response) => {
            if (chrome.runtime.lastError) {
                resolve('pending');
            } else if (response && response.status === 'AI Engine Online') {
                resolve('ready');
            } else if (response && response.status === 'AI Engine Failed') {
                resolve('failed');
            } else {
                resolve('pending');
            }
        });
    });
}

async function ensureOffscreenDocument() {
    if (aiEngineReady) return true;
    if (aiEngineFatalError) return false; // don't retry forever after a real failure

    const existingContexts = await chrome.runtime.getContexts({
        contextTypes: ['OFFSCREEN_DOCUMENT']
    });

    if (existingContexts.length === 0) {
        if (!creatingDocument) {
            console.log('⏳ Creating offscreen document...');
            creatingDocument = chrome.offscreen.createDocument({
                url: 'offscreen.html',
                reasons: ['DOM_PARSER', 'WORKERS'],
                justification: 'Process image tensors locally.'
            });
        }
        await creatingDocument;
        creatingDocument = null;
    }

    if (!aiEngineReady && !aiEngineFatalError) {
        if (!engineBooting) {
            console.log('🔌 Loading ONNX model...');

            engineBooting = new Promise(async (resolve) => {
                let attempts = 0;
                let result = 'pending';

                // FIX: bounded retry loop instead of an infinite while(true).
                while (attempts < MAX_BOOT_RETRIES) {
                    result = await pingEngine();
                    if (result === 'ready' || result === 'failed') break;

                    attempts++;
                    await new Promise(r => setTimeout(r, 250));
                }

                if (result === 'ready') {
                    console.log('🟢 AI engine is loaded and ready.');
                    aiEngineReady = true;
                } else if (result === 'failed') {
                    console.error('🔴 AI engine reported a fatal load failure.');
                    aiEngineFatalError = 'model_load_failed';
                } else {
                    console.error('🔴 AI engine did not respond in time.');
                    aiEngineFatalError = 'boot_timeout';
                }
                resolve();
            });
        }
        await engineBooting;
        engineBooting = null;
    }

    return aiEngineReady;
}

function clearWatchdog() {
    if (jobWatchdog) {
        clearTimeout(jobWatchdog);
        jobWatchdog = null;
    }
}

function processNextInQueue() {
    if (isProcessing || imageQueue.length === 0) return;
    isProcessing = true;

    const nextJob = imageQueue.shift();
    console.log(`📤 Forwarding to AI (${imageQueue.length} remaining in queue)...`);

    // FIX: watchdog guarantees the queue can never hang forever, even in the
    // unlikely case the offscreen document is killed mid-inference and no
    // INFERENCE_RESULT message ever arrives.
    clearWatchdog();
    jobWatchdog = setTimeout(() => {
        console.warn('⏱️ Job timed out, moving on:', nextJob.src);
        isProcessing = false;
        processNextInQueue();
    }, JOB_TIMEOUT_MS);

    chrome.runtime.sendMessage({
        type: 'PROCESS_TENSOR',
        src: nextJob.src,
        tabId: nextJob.tabId
    });
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {

    if (message.type === 'ANALYZE_IMAGE') {
        ensureOffscreenDocument().then((ready) => {
            if (!ready) {
                console.warn('AI engine unavailable, dropping image:', message.src);
                return;
            }
            imageQueue.push({ src: message.src, tabId: sender.tab.id });
            processNextInQueue();
        });
    }

    if (message.type === 'INFERENCE_RESULT') {
        clearWatchdog();

        if (message.error) {
            console.warn(`⚠️ Inference failed for ${message.src}: ${message.error}`);
        } else {
            console.log(`✅ AI scored image! Confidence: ${(message.score * 100).toFixed(1)}%`);
            if (message.tabId) {
                chrome.tabs.sendMessage(message.tabId, {
                    type: 'SHOW_SCORE',
                    src: message.src,
                    score: message.score
                }).catch(() => {});
            }
        }

        isProcessing = false;
        processNextInQueue();
    }
});
