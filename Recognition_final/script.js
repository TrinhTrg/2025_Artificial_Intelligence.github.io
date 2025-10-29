window.addEventListener('load', () => {
    const canvas = document.getElementById('drawing-canvas');
    const context = canvas.getContext('2d');

    // Controls
    const lineWidthInput = document.getElementById('lineWidth');
    const lineWidthValue = document.getElementById('lineWidthValue');
    const lineColorInput = document.getElementById('lineColor');
    const clearButton = document.getElementById('clear-btn');
    const recognizeButton = document.getElementById('recognize-btn');

    // Result displays
    const resultBinary = document.getElementById('result-binary');
    const resultLogistic = document.getElementById('result-logistic');
    const resultCNN = document.getElementById('result-cnn');
    const currentDigit = document.getElementById('current-digit');

    // Đặt nền canvas là màu trắng
    context.fillStyle = "white";
    context.fillRect(0, 0, canvas.width, canvas.height);

    let isPainting = false;
    let lastX = 0;
    let lastY = 0;

    function startPosition(e) {
        isPainting = true;
        [lastX, lastY] = [e.offsetX, e.offsetY];
        draw(e);
    }

    function endPosition() {
        isPainting = false;
        context.beginPath();
    }

    function draw(e) {
        if (!isPainting) return;

        context.lineWidth = lineWidthInput.value;
        context.lineCap = 'round';
        context.lineJoin = 'round';
        context.strokeStyle = lineColorInput.value;

        context.lineTo(e.offsetX, e.offsetY);
        context.stroke();
        context.beginPath();
        context.moveTo(e.offsetX, e.offsetY);
    }
    
    function clearCanvas() {
        context.fillStyle = "white";
        context.fillRect(0, 0, canvas.width, canvas.height);
        
        // Reset results
        resultBinary.textContent = '-';
        resultLogistic.textContent = '-';
        resultCNN.textContent = '-';
        currentDigit.textContent = '?';
    }

    async function recognizeAllMethods() {
        const imageDataURL = canvas.toDataURL('image/png');

        // Hiển thị trạng thái đang xử lý
        resultBinary.textContent = '...';
        resultLogistic.textContent = '...';
        resultCNN.textContent = '...';

        try {
            // Gửi request đến server cho tất cả các phương pháp
            const methods = [
                { endpoint: '/recognize/binary', element: resultBinary },
                { endpoint: '/recognize/logistic', element: resultLogistic },
                { endpoint: '/recognize/cnn', element: resultCNN }
            ];

            for (const method of methods) {
                try {
                    const response = await fetch(`http://127.0.0.1:5001${method.endpoint}`, {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ imageData: imageDataURL }),
                    });

                    if (response.ok) {
                        const data = await response.json();
                        method.element.textContent = data.digit;
                        
                        // Cập nhật số hiện tại nếu có kết quả hợp lệ
                        if (data.digit !== '?' && currentDigit.textContent === '?') {
                            currentDigit.textContent = data.digit;
                        }
                    } else {
                        method.element.textContent = '!';
                    }
                } catch (error) {
                    console.error(`Error with ${method.endpoint}:`, error);
                    method.element.textContent = '!';
                }
            }

        } catch (error) {
            console.error("Error during recognition:", error);
            alert("Recognition error! Please check if the server is running on port 5001");
        }
    }

    // Cập nhật hiển thị giá trị line width
    lineWidthInput.addEventListener('input', () => {
        lineWidthValue.textContent = lineWidthInput.value;
    });

    // Cập nhật hiển thị màu sắc
    lineColorInput.addEventListener('input', () => {
        const colorLabels = {
            '#000000': 'Black',
            '#ff0000': 'Red',
            '#0000ff': 'Blue',
            '#008000': 'Green',
            '#ffff00': 'Yellow'
        };
        const colorSpan = lineColorInput.nextElementSibling;
        colorSpan.textContent = colorLabels[lineColorInput.value] || lineColorInput.value;
    });

    // Event Listeners cho canvas
    canvas.addEventListener('mousedown', startPosition);
    canvas.addEventListener('mouseup', endPosition);
    canvas.addEventListener('mouseout', endPosition);
    canvas.addEventListener('mousemove', draw);
    
    // Event Listeners cho nút
    clearButton.addEventListener('click', clearCanvas);
    recognizeButton.addEventListener('click', recognizeAllMethods);

    // Hỗ trợ touch cho mobile devices
    canvas.addEventListener('touchstart', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        const mouseEvent = new MouseEvent('mousedown', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    });

    canvas.addEventListener('touchmove', (e) => {
        e.preventDefault();
        const touch = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        const mouseEvent = new MouseEvent('mousemove', {
            clientX: touch.clientX,
            clientY: touch.clientY
        });
        canvas.dispatchEvent(mouseEvent);
    });

    canvas.addEventListener('touchend', (e) => {
        e.preventDefault();
        const mouseEvent = new MouseEvent('mouseup', {});
        canvas.dispatchEvent(mouseEvent);
    });

    // Khởi tạo
    clearCanvas();
});