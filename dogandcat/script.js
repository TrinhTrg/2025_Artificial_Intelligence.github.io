class DogCatClassifier {
    constructor() {
        this.initializeEventListeners();
        this.dogCount = 0;
        this.catCount = 0;
    }

    initializeEventListeners() {
        const fileInput = document.getElementById('fileInput');
        const uploadArea = document.getElementById('uploadArea');
        
        // Click to upload
        uploadArea.addEventListener('click', () => {
            fileInput.click();
        });
        
        // File selection
        fileInput.addEventListener('change', (e) => {
            this.handleFileSelect(e);
        });
        
        // Drag and drop
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                this.handleFileSelect(e);
            }
        });
    }
    
    handleFileSelect(event) {
        const file = event.target.files[0];
        if (!file) return;
        
        // Hiển thị thông tin file
        this.displayFileInfo(file);
        
        // Hiển thị preview
        this.displayImagePreview(file);
        
        // Gửi lên server để nhận dạng
        this.uploadAndClassify(file);
    }
    
    displayFileInfo(file) {
        const fileInfo = document.getElementById('fileInfo');
        const fileSize = (file.size / 1024 / 1024).toFixed(2);
        
        fileInfo.innerHTML = `
            <strong>Selected File:</strong> ${file.name}<br>
            <strong>Size:</strong> ${fileSize} MB<br>
            <strong>Type:</strong> ${file.type}
        `;
    }
    
    displayImagePreview(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            const previewImage = document.getElementById('previewImage');
            previewImage.src = e.target.result;
            
            // Hiển thị section kết quả
            document.getElementById('resultsSection').style.display = 'block';
        };
        reader.readAsDataURL(file);
    }
    
    async uploadAndClassify(file) {
        const formData = new FormData();
        formData.append('file', file);
        
        // Hiển thị trạng thái loading
        this.showLoadingState();
        
        try {
            const response = await fetch('/', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const data = await response.json();
            
            if (data.error) {
                this.showError(data.error);
            } else {
                this.displayResult(data);
                this.updateAnimalColumn(data);
            }
            
        } catch (error) {
            console.error('Error:', error);
            this.showError('Failed to classify image. Please try again.');
        }
    }
    
    showLoadingState() {
        const resultBadge = document.getElementById('resultBadge');
        const predictionText = document.getElementById('predictionText');
        
        resultBadge.className = 'result-badge unknown';
        predictionText.textContent = 'Analyzing...';
        document.getElementById('confidenceValue').textContent = '--%';
    }
    
    displayResult(data) {
        const resultBadge = document.getElementById('resultBadge');
        const predictionText = document.getElementById('predictionText');
        const confidenceValue = document.getElementById('confidenceValue');
        
        // Cập nhật kết quả
        predictionText.textContent = data.prediction;
        
        // Đặt màu và class dựa trên kết quả
        if (data.prediction === 'Dog') {
            resultBadge.className = 'result-badge dog';
            this.dogCount++;
        } else if (data.prediction === 'Cat') {
            resultBadge.className = 'result-badge cat';
            this.catCount++;
        } else {
            resultBadge.className = 'result-badge unknown';
        }
        
        // Giả lập confidence (trong thực tế sẽ lấy từ model)
        const confidence = Math.floor(Math.random() * 30) + 70; // 70-99%
        confidenceValue.textContent = `${confidence}%`;
        
        // Cập nhật preview image nếu có base64 data
        if (data.image_data) {
            document.getElementById('previewImage').src = data.image_data;
        }
    }
    
    updateAnimalColumn(data) {
        const animalType = data.prediction.toLowerCase();
        const columnId = `${animalType}Images`;
        const column = document.getElementById(columnId);
        
        // Xóa placeholder nếu có
        const placeholder = column.querySelector('.placeholder');
        if (placeholder) {
            placeholder.remove();
        }
        
        // Tạo element ảnh mới
        const imgElement = document.createElement('img');
        imgElement.src = data.image_data || `/uploads/${data.filename}`;
        imgElement.alt = data.prediction;
        imgElement.title = `Classified as ${data.prediction}`;
        
        // Thêm vào đầu danh sách
        column.insertBefore(imgElement, column.firstChild);
        
        // Giới hạn số lượng ảnh hiển thị
        if (column.children.length > 6) {
            column.removeChild(column.lastChild);
        }
    }
    
    showError(message) {
        const resultBadge = document.getElementById('resultBadge');
        const predictionText = document.getElementById('predictionText');
        
        resultBadge.className = 'result-badge unknown';
        predictionText.textContent = 'Error';
        document.getElementById('confidenceValue').textContent = '0%';
        
        alert(`Error: ${message}`);
    }
}

// Khởi tạo ứng dụng khi trang load
document.addEventListener('DOMContentLoaded', () => {
    new DogCatClassifier();
    
    // Kiểm tra kết nối server
    fetch('/health')
        .then(response => response.json())
        .then(data => {
            console.log('Server status:', data);
        })
        .catch(error => {
            console.warn('Cannot connect to server:', error);
        });
});