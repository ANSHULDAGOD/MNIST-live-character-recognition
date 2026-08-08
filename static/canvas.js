document.addEventListener('DOMContentLoaded', () => {
    const canvas = document.getElementById('digitCanvas');
    const ctx = canvas.getContext('2d');
    const clearBtn = document.getElementById('clearBtn');
    const predictedDigit = document.getElementById('predictedDigit');
    const confidenceText = document.getElementById('confidenceText');
    const probabilityBars = document.getElementById('probabilityBars');

    let isDrawing = false;

    // Set drawing brush style
    ctx.lineWidth = 18;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'black';

    initProbabilityBars();
    clearCanvas();

    // Drawing Listeners
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseleave', stopDrawing);

    // Touch support for mobile/touchscreen devices
    canvas.addEventListener('touchstart', (e) => {
        const touch = e.touches[0];
        canvas.dispatchEvent(new MouseEvent('mousedown', { clientX: touch.clientX, clientY: touch.clientY }));
    });
    canvas.addEventListener('touchmove', (e) => {
        const touch = e.touches[0];
        canvas.dispatchEvent(new MouseEvent('mousemove', { clientX: touch.clientX, clientY: touch.clientY }));
    });
    canvas.addEventListener('touchend', () => {
        canvas.dispatchEvent(new MouseEvent('mouseup', {}));
    });

    clearBtn.addEventListener('click', clearCanvas);

    function startDrawing(e) {
        isDrawing = true;
        ctx.beginPath();
        const pos = getPos(e);
        ctx.moveTo(pos.x, pos.y);
    }

    function draw(e) {
        if (!isDrawing) return;
        const pos = getPos(e);
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
    }

    function stopDrawing() {
        if (!isDrawing) return;
        isDrawing = false;
        predictDigit();
    }

    function getPos(e) {
        const rect = canvas.getBoundingClientRect();
        return {
            x: e.clientX - rect.left,
            y: e.clientY - rect.top
        };
    }

    function clearCanvas() {
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        predictedDigit.textContent = '-';
        confidenceText.textContent = 'Confidence: 0%';
        resetProbabilityBars();
    }

    function initProbabilityBars() {
        probabilityBars.innerHTML = '';
        for (let i = 0; i < 10; i++) {
            const row = document.createElement('div');
            row.className = 'prob-row';
            row.innerHTML = `
                <span class="prob-label">${i}</span>
                <div class="prob-track">
                    <div class="prob-fill" id="fill-${i}"></div>
                </div>
                <span class="prob-val" id="val-${i}">0%</span>
            `;
            probabilityBars.appendChild(row);
        }
    }

    function resetProbabilityBars() {
        for (let i = 0; i < 10; i++) {
            const fill = document.getElementById(`fill-${i}`);
            const val = document.getElementById(`val-${i}`);
            if (fill) {
                fill.style.width = '0%';
                fill.classList.remove('active');
            }
            if (val) val.textContent = '0%';
        }
    }

    async function predictDigit() {
        const imageData = canvas.toDataURL('image/png');

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: imageData })
            });

            const data = await response.json();
            if (data.error) return;

            predictedDigit.textContent = data.digit;
            confidenceText.textContent = `Confidence: ${data.confidence}%`;

            // Update digit probability bars
            for (let i = 0; i < 10; i++) {
                const fill = document.getElementById(`fill-${i}`);
                const val = document.getElementById(`val-${i}`);
                const prob = (data.probabilities[i] * 100).toFixed(1);

                if (fill) {
                    fill.style.width = `${prob}%`;
                    fill.classList.toggle('active', i === data.digit);
                }
                if (val) val.textContent = `${prob}%`;
            }
        } catch (err) {
            console.error('Prediction network request failed:', err);
        }
    }
});