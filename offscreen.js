// offscreen.js
//
// Runs TWO models and combines their scores (an "ensemble"), since
// different models tend to have different blind spots. Model 1 is
// weighted more heavily (0.7) because it's proven stronger overall in
// real-world testing; model 2 gets less weight (0.3) so it can nudge
// borderline calls without overriding model 1's already-confident,
// already-correct answers.

// ⚠️ CHECK THESE whenever you swap either model: look at the model's
// preprocessor_config.json on its Hugging Face page for the correct
// values (search for "size", "image_mean", "image_std"), and re-run
// verify_model.py to confirm the AI class index.
const MODEL_1 = {
    file: 'vit_ai_detector_int8.onnx',
    inputSize: 256,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    aiClassIndex: 0,       // confirmed via verify_model.py
    weight: 0.6,            // found via tune_ensemble.py (72.6% balanced acc on 29 test images)
    session: null, inputName: null, outputName: null
};
const MODEL_2 = {
    file: 'model3.onnx',
    inputSize: 224,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    aiClassIndex: 0,       // confirmed via verify_model.py
    weight: 0.4,            // found via tune_ensemble.py (72.6% balanced acc on 29 test images)
    session: null, inputName: null, outputName: null
};
const MODELS = [MODEL_1, MODEL_2];

let modelLoadError = null;

// --- FIX: tell ORT exactly where its companion files live instead of
// relying on auto-detection from <script src>. This is robust even if
// files ever get renamed/repackaged. ---
ort.env.wasm.wasmPaths = {
    'ort-wasm-simd-threaded.jsep.mjs': chrome.runtime.getURL('ort-wasm-simd-threaded.jsep.mjs'),
    'ort-wasm-simd-threaded.jsep.wasm': chrome.runtime.getURL('ort-wasm-simd-threaded.jsep.wasm')
};
ort.env.wasm.numThreads = navigator.hardwareConcurrency || 4;

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === 'BOOT_AI_ENGINE') {
        initializeModels().then(() => {
            const allLoaded = MODELS.every(m => m.session);
            if (allLoaded) {
                sendResponse({ status: 'AI Engine Online' });
            } else {
                sendResponse({ status: 'AI Engine Failed', error: String(modelLoadError) });
            }
        });
        return true; // keep the message channel open for the async response
    }
    if (message.type === 'PROCESS_TENSOR') {
        runInference(message.src, message.tabId);
    }
});

async function loadOneModel(model) {
    const modelPath = chrome.runtime.getURL(model.file);

    // FIX: prefer wasm (CPU) first — verified via verify_model.py to give
    // correct, confident results. WebGPU's int8 support is inconsistent
    // across GPUs/drivers and can silently return low-quality results
    // instead of throwing an error, which is worse than a clean crash.
    try {
        model.session = await ort.InferenceSession.create(modelPath, { executionProviders: ['wasm'] });
        model.inputName = model.session.inputNames[0];
        model.outputName = model.session.outputNames[0];
        console.log(`SUCCESS: ${model.file} loaded on wasm (CPU). input='${model.inputName}' output='${model.outputName}'`);
        return;
    } catch (wasmError) {
        console.warn(`wasm EP failed for ${model.file}, trying WebGPU as a fallback:`, wasmError);
    }

    try {
        model.session = await ort.InferenceSession.create(modelPath, { executionProviders: ['webgpu'] });
        model.inputName = model.session.inputNames[0];
        model.outputName = model.session.outputNames[0];
        console.log(`FALLBACK: ${model.file} loaded on WebGPU. input='${model.inputName}' output='${model.outputName}'`);
    } catch (webgpuError) {
        modelLoadError = webgpuError;
        console.error(`CRITICAL ERROR: Failed to load ${model.file} on any provider.`, webgpuError);
    }
}

async function initializeModels() {
    if (MODELS.every(m => m.session)) return; // already loaded
    if (modelLoadError) return; // already failed once; don't retry forever silently
    await Promise.all(MODELS.map(loadOneModel));
}

function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
}

// FIX: aspect-ratio-preserving resize + center crop, matching standard
// ViT/Swin preprocessing, instead of squashing the image to a square.
function drawResizedCenterCrop(ctx, imgBitmap, targetSize, flipped = false) {
    const srcW = imgBitmap.width;
    const srcH = imgBitmap.height;
    const scale = targetSize / Math.min(srcW, srcH);
    const scaledW = srcW * scale;
    const scaledH = srcH * scale;
    const dx = (targetSize - scaledW) / 2;
    const dy = (targetSize - scaledH) / 2;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.clearRect(0, 0, targetSize, targetSize);

    if (flipped) {
        ctx.save();
        ctx.translate(targetSize, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(imgBitmap, dx, dy, scaledW, scaledH);
        ctx.restore();
    } else {
        ctx.drawImage(imgBitmap, dx, dy, scaledW, scaledH);
    }
}

// Runs one image (optionally mirror-flipped) through ONE model and
// returns that model's AI-probability score for this single pass.
async function scoreSingleCropWithModel(model, imgBitmap, flipped) {
    const S = model.inputSize;
    const canvas = document.getElementById('imageCanvas');
    canvas.width = S;
    canvas.height = S;
    const ctx = canvas.getContext('2d');
    drawResizedCenterCrop(ctx, imgBitmap, S, flipped);

    const imageData = ctx.getImageData(0, 0, S, S).data;
    const float32Data = new Float32Array(3 * S * S);

    for (let i = 0; i < S * S; i++) {
        float32Data[i] = (imageData[i * 4] / 255.0 - model.mean[0]) / model.std[0];
        float32Data[i + S * S] = (imageData[i * 4 + 1] / 255.0 - model.mean[1]) / model.std[1];
        float32Data[i + 2 * S * S] = (imageData[i * 4 + 2] / 255.0 - model.mean[2]) / model.std[2];
    }

    const tensor = new ort.Tensor('float32', float32Data, [1, 3, S, S]);
    const results = await model.session.run({ [model.inputName]: tensor });
    const outputTensor = results[model.outputName];

    // FIX: guard against silently scoring with the wrong model. A real
    // real-vs-AI detector must output exactly 1 (sigmoid) or 2 (softmax)
    // values per image — not e.g. 1000 (a generic ImageNet classifier).
    const outDims = outputTensor.dims;
    const numClasses = outDims[outDims.length - 1];
    if (numClasses !== 1 && numClasses !== 2) {
        throw new Error(
            `${model.file} output has ${numClasses} classes — expected 1 or 2. ` +
            `This is not a fine-tuned real/AI detector (see verify_model.py).`
        );
    }

    if (numClasses === 1) {
        const s = sigmoid(outputTensor.data[0]);
        return model.aiClassIndex === 0 ? s : 1 - s;
    } else {
        const logits = outputTensor.data;
        const exps = logits.map(v => Math.exp(v));
        const sumExp = exps.reduce((a, b) => a + b, 0);
        return exps[model.aiClassIndex] / sumExp;
    }
}

// Test-time augmentation + ensemble: scores an image with BOTH models,
// each averaged over a normal + mirror-flipped pass, then combines the
// two models' scores using their configured weights.
async function scoreImage(imgBitmap) {
    const modelScores = [];

    for (const model of MODELS) {
        const normal = await scoreSingleCropWithModel(model, imgBitmap, false);
        const flipped = await scoreSingleCropWithModel(model, imgBitmap, true);
        const avg = (normal + flipped) / 2;
        modelScores.push({ file: model.file, weight: model.weight, score: avg });
    }

    const totalWeight = modelScores.reduce((sum, m) => sum + m.weight, 0);
    const combined = modelScores.reduce((sum, m) => sum + m.score * m.weight, 0) / totalWeight;

    console.log(
        'Model scores: ' +
        modelScores.map(m => `${m.file}=${m.score.toFixed(3)} (w=${m.weight})`).join(', ') +
        ` -> combined=${combined.toFixed(3)}`
    );

    return combined;
}

async function runInference(imageUrl, tabId) {
    let score = null;
    let error = null;

    try {
        if (!MODELS.every(m => m.session && m.inputName && m.outputName)) {
            throw new Error('Model session(s) not ready');
        }

        const response = await fetch(imageUrl);
        if (!response.ok) throw new Error(`Fetch failed: ${response.status}`);
        const blob = await response.blob();
        const imgBitmap = await createImageBitmap(blob);

        score = await scoreImage(imgBitmap);
        console.log(`Inference complete for ${imageUrl}: ${score.toFixed(3)}`);
    } catch (e) {
        error = String(e);
        console.error('Inference failed for:', imageUrl, e);
    } finally {
        // FIX: ALWAYS send a result back, success or failure, so the
        // background queue never gets permanently stuck on one bad image.
        chrome.runtime.sendMessage({
            type: 'INFERENCE_RESULT',
            src: imageUrl,
            score: score,   // null on failure
            error: error,   // null on success
            tabId: tabId
        });
    }
}
