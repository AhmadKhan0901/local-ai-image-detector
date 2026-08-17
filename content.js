// content.js
console.log("🔍 AI Image Detector: Active and watching for high-res images...");

// FIX: removes any leftover badge/outline from a previous image, so that
// when a page swaps a picture into the same <img> element (e.g. clicking
// "Next" on a quiz), we don't keep showing a stale, now-wrong badge while
// the new image is being analyzed.
function clearBadge(img) {
    img.style.outline = '';
    const parent = img.parentElement;
    if (parent) {
        const oldBadge = parent.querySelector('.ai-badge');
        if (oldBadge) oldBadge.remove();
    }
}

// --- 1. THE ADVANCED IMAGE SCANNER ---

function processImage(img) {
    // CRITICAL FIX: Use currentSrc to bypass low-res thumbnails in Next.js/React
    const finalSrc = img.currentSrc || img.src;

    if (!finalSrc || finalSrc.startsWith('data:image')) return;
    
    // Skip if we already scanned this exact high-res URL
    if (img.dataset.scannedSrc === finalSrc) return;

    // FIX: the picture in this <img> element actually changed (not just a
    // first-time scan) — clear its old badge right now instead of leaving
    // it showing stale, mismatched info until the new score arrives.
    if (img.dataset.scannedSrc) {
        clearBadge(img);
    }

    img.onload = () => {
        const loadedSrc = img.currentSrc || img.src;
        if (loadedSrc.startsWith('data:image')) return;

        // Ensure we are only measuring the fully rendered image size
        if (img.clientWidth > 150 && img.clientHeight > 150) {
            
            img.dataset.scannedSrc = loadedSrc; 
            console.log("Found valid high-res image:", loadedSrc.substring(0, 60) + "...");
            
            chrome.runtime.sendMessage({
                type: 'ANALYZE_IMAGE',
                src: loadedSrc
            });
        }
    };
    
    if (img.complete) {
        img.onload();
    }
}

document.querySelectorAll('img').forEach(processImage);

const observer = new MutationObserver((mutations) => {
    mutations.forEach((mutation) => {
        if (mutation.type === 'childList') {
            mutation.addedNodes.forEach((node) => {
                if (node.tagName === 'IMG') {
                    processImage(node);
                } else if (node.querySelectorAll) {
                    node.querySelectorAll('img').forEach(processImage);
                }
            });
        } 
        // CRITICAL FIX: Watch for 'srcset' swaps, not just 'src'
        else if (mutation.type === 'attributes' && (mutation.attributeName === 'src' || mutation.attributeName === 'srcset')) {
            processImage(mutation.target);
        }
    });
});

observer.observe(document.body, { 
    childList: true, 
    subtree: true, 
    attributes: true, 
    // Now watching srcset to catch the high-res swap
    attributeFilter: ['src', 'srcset'] 
});


// --- 2. NON-DESTRUCTIVE UI BADGE PAINTER ---

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.type === 'SHOW_SCORE') {
        const allImages = document.querySelectorAll('img');
        
        allImages.forEach(img => {
            const currentSrc = img.currentSrc || img.src;
            
            if (currentSrc === message.src) {
                const parent = img.parentElement;
                
                // Ensure the existing parent can anchor our absolute badge
                if (window.getComputedStyle(parent).position === 'static') {
                    parent.style.position = 'relative';
                }
                
                // Remove old badge if the image dynamically updated
                clearBadge(img);
                
                const badge = document.createElement('div');
                badge.className = 'ai-badge';
                badge.style.position = 'absolute';
                
                // Calculate position based on the image's offset within the parent
                badge.style.top = (img.offsetTop + 10) + 'px';
                badge.style.left = (img.offsetLeft + 10) + 'px';
                
                badge.style.padding = '6px 10px';
                badge.style.color = '#fff';
                badge.style.fontWeight = '900';
                badge.style.borderRadius = '6px';
                badge.style.zIndex = '2147483647'; 
                badge.style.fontFamily = 'Arial, sans-serif';
                badge.style.boxShadow = '0px 4px 6px rgba(0,0,0,0.5)';
                badge.style.pointerEvents = 'none'; 

                const confidence = (message.score * 100).toFixed(1);
                
                if (confidence >= 65.0) {
                    badge.innerText = `🤖 AI: ${confidence}%`;
                    badge.style.backgroundColor = 'rgba(220, 38, 38, 0.95)';
                    // Use 'outline' instead of 'border' to avoid breaking CSS grids
                    img.style.outline = '4px solid #dc2626'; 
                } else {
                    badge.innerText = `📸 Real: ${(100 - confidence).toFixed(1)}%`;
                    badge.style.backgroundColor = 'rgba(22, 163, 74, 0.95)';
                    img.style.outline = '4px solid #16a34a';
                }
                
                // Inject the badge directly into the existing DOM structure
                parent.appendChild(badge);
            }
        });
    }
});