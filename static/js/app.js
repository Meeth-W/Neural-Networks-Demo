/**
 * ==========================================================================
 * Neural Network Digit Recognition — Frontend Application
 * ==========================================================================
 *
 * This script handles:
 *   1. Drawing on the canvas with mouse and touch events
 *   2. Sending the canvas image to the Flask API for prediction
 *   3. Displaying prediction results with animated confidence bars
 *
 * How the Drawing Works:
 *   - The HTML canvas element provides a 2D drawing surface
 *   - We track mouse/touch movements and draw lines between points
 *   - The canvas is 280×280 pixels (10x the MNIST 28×28 resolution)
 *   - When predicting, the canvas is sent as a base64-encoded PNG
 *
 * Canvas Coordinate System:
 *   (0,0) ────────── (280,0)
 *     │                  │
 *     │    Drawing       │
 *     │    Area          │
 *     │                  │
 *   (0,280) ──────── (280,280)
 */


// ==========================================================================
// DOM Element References
// ==========================================================================

/** @type {HTMLCanvasElement} The drawing canvas element */
const canvas = document.getElementById('drawingCanvas');

/** @type {CanvasRenderingContext2D} 2D rendering context for drawing */
const ctx = canvas.getContext('2d');

/** @type {HTMLButtonElement} Button to trigger digit prediction */
const predictBtn = document.getElementById('predictBtn');

/** @type {HTMLButtonElement} Button to clear the canvas */
const clearBtn = document.getElementById('clearBtn');

/** @type {HTMLInputElement} Slider to control brush size */
const brushSizeInput = document.getElementById('brushSize');

/** @type {HTMLDivElement} Hint overlay shown before first draw */
const canvasHint = document.getElementById('canvasHint');

// Result display elements
const emptyState = document.getElementById('emptyState');
const predictionResults = document.getElementById('predictionResults');
const loadingState = document.getElementById('loadingState');
const predictedDigit = document.getElementById('predictedDigit');
const confidenceValue = document.getElementById('confidenceValue');
const probabilityBars = document.getElementById('probabilityBars');


// ==========================================================================
// Drawing State
// ==========================================================================

/**
 * Tracks whether the user is currently drawing (mouse/touch is held down).
 * @type {boolean}
 */
let isDrawing = false;

/**
 * Last recorded X position of the cursor/touch.
 * Used to draw a line from the last position to the current position.
 * @type {number}
 */
let lastX = 0;

/**
 * Last recorded Y position of the cursor/touch.
 * @type {number}
 */
let lastY = 0;

/**
 * Whether the user has drawn anything on the canvas.
 * Used to hide the "Draw here" hint after first stroke.
 * @type {boolean}
 */
let hasDrawn = false;


// ==========================================================================
// Canvas Initialization
// ==========================================================================

/**
 * Initialize the canvas with a black background and white drawing settings.
 *
 * Why black background with white drawing?
 *   - MNIST images have black backgrounds with white/gray digits
 *   - Our canvas mimics this format so the model sees familiar data
 *   - No need to invert colors during preprocessing
 */
function initializeCanvas() {
    // Fill canvas with black background
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Configure drawing style
    ctx.strokeStyle = '#FFFFFF';      // White ink (matches MNIST digit color)
    ctx.lineWidth = brushSizeInput.value;  // Default brush size
    ctx.lineCap = 'round';            // Round line endings for smooth strokes
    ctx.lineJoin = 'round';           // Round line joins for smooth corners

    // Enable anti-aliasing for smoother lines
    ctx.imageSmoothingEnabled = true;
}

// Initialize on page load
initializeCanvas();


// ==========================================================================
// Drawing Functions
// ==========================================================================

/**
 * Get the canvas-relative coordinates from a mouse or touch event.
 *
 * The canvas element may be offset from the page origin, so we need to
 * subtract the canvas's bounding rectangle to get coordinates relative
 * to the canvas itself.
 *
 * @param {MouseEvent|TouchEvent} e - The input event
 * @returns {{ x: number, y: number }} Canvas-relative coordinates
 */
function getCanvasCoordinates(e) {
    const rect = canvas.getBoundingClientRect();

    // Handle both mouse and touch events
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;

    // Scale coordinates if the canvas display size differs from its resolution
    // This happens when CSS scales the canvas (e.g., on mobile)
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    return {
        x: (clientX - rect.left) * scaleX,
        y: (clientY - rect.top) * scaleY
    };
}

/**
 * Start a new drawing stroke.
 *
 * Called when the user presses the mouse button or touches the canvas.
 * Records the starting position for the line.
 *
 * @param {MouseEvent|TouchEvent} e - The input event
 */
function startDrawing(e) {
    e.preventDefault(); // Prevent scrolling on touch devices
    isDrawing = true;

    const coords = getCanvasCoordinates(e);
    lastX = coords.x;
    lastY = coords.y;

    // Hide the "Draw here" hint after first interaction
    if (!hasDrawn) {
        hasDrawn = true;
        canvasHint.style.opacity = '0';
    }
}

/**
 * Continue drawing as the cursor/touch moves.
 *
 * This draws a line segment from the last position to the current position.
 * Drawing many small line segments creates a smooth, continuous stroke.
 *
 * @param {MouseEvent|TouchEvent} e - The input event
 */
function draw(e) {
    e.preventDefault();
    if (!isDrawing) return;

    const coords = getCanvasCoordinates(e);

    // Update brush size from the slider (in case it changed)
    ctx.lineWidth = brushSizeInput.value;

    // Draw a line segment from the last position to the current position
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);       // Start point
    ctx.lineTo(coords.x, coords.y); // End point
    ctx.stroke();                     // Actually render the line

    // Update last position for the next segment
    lastX = coords.x;
    lastY = coords.y;
}

/**
 * End the current drawing stroke.
 *
 * Called when the mouse button is released or the touch ends.
 */
function stopDrawing() {
    isDrawing = false;
}


// ==========================================================================
// Event Listeners — Mouse Events
// ==========================================================================

canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing); // Stop drawing when cursor leaves canvas


// ==========================================================================
// Event Listeners — Touch Events (for mobile/tablet)
// ==========================================================================

canvas.addEventListener('touchstart', startDrawing, { passive: false });
canvas.addEventListener('touchmove', draw, { passive: false });
canvas.addEventListener('touchend', stopDrawing);
canvas.addEventListener('touchcancel', stopDrawing);


// ==========================================================================
// Clear Canvas
// ==========================================================================

/**
 * Clear the canvas and reset all state.
 *
 * This resets the canvas to a black background, hides prediction results,
 * and shows the empty state / hint again.
 */
clearBtn.addEventListener('click', () => {
    // Reset canvas to black background
    initializeCanvas();

    // Reset drawing state
    hasDrawn = false;
    canvasHint.style.opacity = '1';

    // Reset results display
    emptyState.classList.remove('hidden');
    predictionResults.classList.add('hidden');
    loadingState.classList.add('hidden');
});


// ==========================================================================
// Prediction API Call
// ==========================================================================

/**
 * Send the canvas image to the server for digit prediction.
 *
 * Pipeline:
 *   1. Convert canvas to base64-encoded PNG (using canvas.toDataURL())
 *   2. Send as JSON POST request to /predict endpoint
 *   3. Receive predicted digit and confidence scores
 *   4. Display results with animated confidence bars
 */
predictBtn.addEventListener('click', async () => {
    // Check if the user has drawn anything
    if (!hasDrawn) {
        // Briefly flash the hint to guide the user
        canvasHint.style.opacity = '1';
        canvasHint.querySelector('span').textContent = 'Please draw a digit first!';
        canvasHint.querySelector('span').classList.add('text-red-400/50');
        setTimeout(() => {
            canvasHint.querySelector('span').textContent = 'Draw here';
            canvasHint.querySelector('span').classList.remove('text-red-400/50');
        }, 2000);
        return;
    }

    // --- Show loading state ---
    emptyState.classList.add('hidden');
    predictionResults.classList.add('hidden');
    loadingState.classList.remove('hidden');

    try {
        // --- Step 1: Convert canvas to base64 PNG ---
        // canvas.toDataURL() returns: "data:image/png;base64,iVBORw0KGgo..."
        const imageData = canvas.toDataURL('image/png');

        // --- Step 2: Send to prediction API ---
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });

        const result = await response.json();

        if (!result.success) {
            throw new Error(result.error || 'Prediction failed');
        }

        // --- Step 3: Display results ---
        displayResults(result);

    } catch (error) {
        console.error('Prediction error:', error);

        // Show error state
        loadingState.classList.add('hidden');
        emptyState.classList.remove('hidden');

        // Display error message briefly
        const emptyIcon = emptyState.querySelector('p');
        const originalText = emptyIcon.innerHTML;
        emptyIcon.innerHTML = `<span class="text-red-400">Error: ${error.message}</span>`;
        setTimeout(() => {
            emptyIcon.innerHTML = originalText;
        }, 3000);
    }
});


// ==========================================================================
// Results Display
// ==========================================================================

/**
 * Display prediction results with animated confidence bars.
 *
 * Creates a horizontal bar chart showing the probability for each digit (0-9).
 * The predicted digit is highlighted with a different color and larger label.
 *
 * @param {Object} result - The prediction result from the API
 * @param {number} result.prediction - The predicted digit (0-9)
 * @param {number} result.confidence - Confidence score (0-1) for predicted digit
 * @param {Object} result.probabilities - Probability scores for all digits
 */
function displayResults(result) {
    // Hide loading, show results
    loadingState.classList.add('hidden');
    predictionResults.classList.remove('hidden');

    // --- Display the big predicted digit ---
    predictedDigit.textContent = result.prediction;
    confidenceValue.textContent = `${(result.confidence * 100).toFixed(1)}%`;

    // --- Build probability bars ---
    probabilityBars.innerHTML = ''; // Clear existing bars

    for (let digit = 0; digit <= 9; digit++) {
        const probability = result.probabilities[digit.toString()] || 0;
        const percentage = (probability * 100).toFixed(1);
        const isPredicted = digit === result.prediction;

        // Create the bar container
        const barHTML = `
            <div class="prob-bar-container">
                <span class="prob-bar-label ${isPredicted ? 'is-predicted' : ''}">${digit}</span>
                <div class="prob-bar-track">
                    <div class="prob-bar-fill ${isPredicted ? 'predicted' : 'default'}"
                         style="width: 0%;"
                         data-target-width="${percentage}%">
                    </div>
                </div>
                <span class="prob-bar-value ${isPredicted ? 'is-predicted' : ''}">${percentage}%</span>
            </div>
        `;

        probabilityBars.insertAdjacentHTML('beforeend', barHTML);
    }

    // --- Animate bars (staggered fill animation) ---
    // Uses requestAnimationFrame for smooth rendering
    requestAnimationFrame(() => {
        const fills = probabilityBars.querySelectorAll('.prob-bar-fill');
        fills.forEach((fill, index) => {
            // Stagger the animation start for each bar
            setTimeout(() => {
                fill.style.width = fill.dataset.targetWidth;
            }, index * 50); // 50ms delay between each bar
        });
    });
}


// ==========================================================================
// Keyboard Shortcuts
// ==========================================================================

document.addEventListener('keydown', (e) => {
    // Press 'C' to clear canvas
    if (e.key === 'c' || e.key === 'C') {
        if (document.activeElement === document.body) {
            clearBtn.click();
        }
    }

    // Press Enter or Space to predict
    if (e.key === 'Enter' || e.key === ' ') {
        if (document.activeElement === document.body) {
            e.preventDefault();
            predictBtn.click();
        }
    }
});
