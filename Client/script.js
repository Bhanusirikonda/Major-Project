const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const classifyBtn = document.getElementById('classifyBtn');
const clearBtn = document.getElementById('clearBtn');
const resultSection = document.getElementById('resultSection');

let selectedFile = null;

/* ---------------- FILE UPLOAD HANDLING ---------------- */

uploadBtn.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', handleFileSelect);

/* ---------------- DRAG & DROP ---------------- */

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

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        fileInput.files = files;
        handleFileSelect();
    }
});

/* ---------------- CLEAR BUTTON ---------------- */

clearBtn.addEventListener('click', () => {
    fileInput.value = '';
    selectedFile = null;
    resultSection.classList.remove('active');

    document.getElementById('architectureType').style.display = 'none';
    document.getElementById('monumentSummary').style.display = 'none';
});

/* ---------------- CLASSIFY BUTTON ---------------- */

classifyBtn.addEventListener('click', () => {
    if (!selectedFile) {
        alert('Please upload an image first');
        return;
    }
    classifyImage();
});

/* ---------------- FILE SELECT ---------------- */

function handleFileSelect() {
    const file = fileInput.files[0];
    if (!file) return;

    if (!file.type.startsWith('image/')) {
        alert('Please select a valid image file');
        return;
    }

    selectedFile = file;
    alert(`Image selected: ${file.name}. Click Classify to process.`);
}

/* ---------------- CLASSIFICATION (REAL BACKEND CALL) ---------------- */

function classifyImage() {
    resultSection.classList.add('active');

    document.getElementById('resultText').textContent =
        `Classifying image: ${selectedFile.name} ...`;

    document.getElementById('architectureType').style.display = 'none';
    document.getElementById('monumentSummary').style.display = 'none';

    // 🔹 Create FormData
    const formData = new FormData();
    formData.append('image', selectedFile);

    // 🔹 Call Flask backend
    fetch('http://localhost:5000/classify', {
        method: 'POST',
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            throw new Error('Server error while classifying image');
        }
        return response.json();
    })
    .then(data => {
        document.getElementById('resultText').textContent =
            'Classification complete!';

        // 🔹 Architecture
        document.getElementById('architectureText').textContent =
            `${data.predicted_architecture} (${data.confidence}%)`;
        document.getElementById('architectureType').style.display = 'block';

        // 🔹 RAG Summary
        document.getElementById('summaryText').textContent =
            data.rag_response;
        document.getElementById('monumentSummary').style.display = 'block';
    })
    .catch(error => {
        console.error(error);
        document.getElementById('resultText').textContent =
            'Error during classification. Please try again.';
    });
}
