const fileInput = document.getElementById('file-input');
const uploadPlaceholder = document.getElementById('upload-placeholder');
const imagePreview = document.getElementById('image-preview');
const analyzeBtn = document.getElementById('analyze-btn');
const loading = document.getElementById('loading');
const resultOverlay = document.getElementById('result-overlay');
const dropArea = document.getElementById('drop-area');

// Result Elements
const resultTitle = document.getElementById('result-title');
const resultDesc = document.getElementById('result-desc');
const resultIcon = document.getElementById('result-icon');
const resultIconBg = document.getElementById('result-icon-bg');
const confidenceScore = document.getElementById('confidence-score');
const confidenceBar = document.getElementById('confidence-bar');

let currentFile = null;

// --- Event Listeners ---

// Handle File Select via Click
fileInput.addEventListener('change', function(e) {
    if (this.files && this.files[0]) {
        handleFileSelect(this.files[0]);
    }
});

// Drag & Drop Effects
dropArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropArea.classList.add('border-medical-primary', 'bg-teal-100');
});

dropArea.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropArea.classList.remove('border-medical-primary', 'bg-teal-100');
});

dropArea.addEventListener('drop', (e) => {
    e.preventDefault();
    dropArea.classList.remove('border-medical-primary', 'bg-teal-100');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        fileInput.files = e.dataTransfer.files; // Update input file
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) return;
    await sendPredictionRequest(currentFile);
});

// --- Functions ---

function handleFileSelect(file) {
    currentFile = file;
    
    // Tampilkan preview gambar
    const reader = new FileReader();
    reader.onload = function(e) {
        imagePreview.src = e.target.result;
        imagePreview.classList.remove('hidden');
        uploadPlaceholder.classList.add('hidden');
        
        // Show Button
        analyzeBtn.classList.remove('hidden');
    }
    reader.readAsDataURL(file);
}

function resetUI() {
    currentFile = null;
    fileInput.value = '';
    
    // Reset View
    resultOverlay.classList.add('hidden');
    imagePreview.classList.add('hidden');
    uploadPlaceholder.classList.remove('hidden');
    analyzeBtn.classList.add('hidden');
    loading.classList.add('hidden');
}

async function sendPredictionRequest(file) {
    // UI State: Loading
    analyzeBtn.classList.add('hidden');
    loading.classList.remove('hidden');
    
    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        // Delay sedikit agar animasi loading terlihat (aesthetic purpose)
        setTimeout(() => {
            loading.classList.add('hidden');
            if (data.success) {
                displayResult(data.raw_label, data.confidence);
            } else {
                alert('Error: ' + (data.error || 'Gagal memproses gambar'));
                analyzeBtn.classList.remove('hidden');
            }
        }, 1500);

    } catch (error) {
        console.error('Error:', error);
        alert('Terjadi kesalahan koneksi ke server.');
        loading.classList.add('hidden');
        analyzeBtn.classList.remove('hidden');
    }
}

function displayResult(rawLabel, confidence) {
    const label = rawLabel.toLowerCase();
    
    let title = "Tidak Diketahui";
    let desc = "Pola tidak dikenali.";
    let icon = "❓";
    let bgColor = "bg-gray-100";
    let barColor = "bg-gray-500";
    let textColor = "text-gray-600";

    // Logic Klasifikasi (Sama seperti sebelumnya)
    if (label.includes('adenocarcinoma')) {
        title = "Adenocarcinoma";
        desc = "Terdeteksi pola sel kanker jenis kelenjar pada citra paru-paru.";
        icon = "⚠️";
        bgColor = "bg-red-50";
        textColor = "text-red-600";
        barColor = "bg-red-500";
    } else if (label.includes('large.cell.carcinoma')) {
        title = "Large Cell Carcinoma";
        desc = "Terdeteksi pola kanker sel besar. Memerlukan pemeriksaan lanjut segera.";
        icon = "⚠️";
        bgColor = "bg-red-50";
        textColor = "text-red-600";
        barColor = "bg-red-500";
    } else if (label.includes('squamous.cell.carcinoma')) {
        title = "Squamous Cell";
        desc = "Terdeteksi pola Kanker Sel Skuamosa pada jaringan.";
        icon = "⚠️";
        bgColor = "bg-red-50";
        textColor = "text-red-600";
        barColor = "bg-red-500";
    } else if (label.includes('normal')) {
        title = "Normal";
        desc = "Paru-paru terlihat sehat. Tidak ditemukan indikasi anomali kanker.";
        icon = "✅";
        bgColor = "bg-green-50";
        textColor = "text-green-600";
        barColor = "bg-green-500";
    }

    // Update UI Elements
    resultTitle.textContent = title;
    resultDesc.textContent = desc;
    resultIcon.textContent = icon;
    
    // Styling Icon Background
    resultIconBg.className = `w-20 h-20 rounded-full flex items-center justify-center mb-4 text-4xl shadow-lg transform transition-transform hover:scale-110 ${bgColor} ${textColor}`;

    // Update Confidence Bar
    confidenceScore.textContent = confidence.toFixed(1) + "%";
    confidenceBar.className = `h-full rounded-full transition-all duration-1000 ${barColor}`;
    
    // Munculkan Result Overlay
    resultOverlay.classList.remove('hidden');
    
    // Trigger Animation Width
    setTimeout(() => {
        confidenceBar.style.width = confidence.toFixed(1) + "%";
    }, 100);
}