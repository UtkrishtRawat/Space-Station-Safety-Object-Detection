// Space Station Safety Detection App JavaScript

// Application data
const appData = {
  "safety_objects": [
    {
      "id": 0,
      "name": "OxygenTank",
      "description": "Critical oxygen supply equipment",
      "color": "#4A90E2",
      "importance": "Critical"
    },
    {
      "id": 1,
      "name": "NitrogenTank", 
      "description": "Nitrogen supply systems",
      "color": "#7ED321",
      "importance": "High"
    },
    {
      "id": 2,
      "name": "FirstAidBox",
      "description": "Emergency medical supplies",
      "color": "#F5A623",
      "importance": "High"
    },
    {
      "id": 3,
      "name": "FireAlarm",
      "description": "Fire detection systems",
      "color": "#D0021B",
      "importance": "Critical"
    },
    {
      "id": 4,
      "name": "SafetySwitchPanel",
      "description": "Safety control interfaces", 
      "color": "#9013FE",
      "importance": "High"
    },
    {
      "id": 5,
      "name": "EmergencyPhone",
      "description": "Emergency communication devices",
      "color": "#50E3C2",
      "importance": "Medium"
    },
    {
      "id": 6,
      "name": "FireExtinguisher",
      "description": "Fire suppression equipment",
      "color": "#BD10E0",
      "importance": "Critical"
    }
  ],
  "performance_metrics": {
    "mAP_50": 0.742,
    "mAP_50_95": 0.521,
    "overall_precision": 0.798,
    "overall_recall": 0.756,
    "overall_f1": 0.776,
    "inference_speed_ms": 28,
    "training_epochs": 100,
    "dataset_size": {
      "train": 2840,
      "val": 560,
      "test": 280
    }
  },
  "class_performance": [
    {"class": "OxygenTank", "precision": 0.834, "recall": 0.789, "f1": 0.811},
    {"class": "NitrogenTank", "precision": 0.812, "recall": 0.798, "f1": 0.805},
    {"class": "FirstAidBox", "precision": 0.756, "recall": 0.734, "f1": 0.745},
    {"class": "FireAlarm", "precision": 0.889, "recall": 0.823, "f1": 0.855},
    {"class": "SafetySwitchPanel", "precision": 0.723, "recall": 0.687, "f1": 0.704},
    {"class": "EmergencyPhone", "precision": 0.798, "recall": 0.756, "f1": 0.776},
    {"class": "FireExtinguisher", "precision": 0.874, "recall": 0.845, "f1": 0.859}
  ],
  "sample_detections": [
    {
      "image": "station_corridor_1.jpg",
      "objects": [
        {"class": "OxygenTank", "confidence": 0.89, "bbox": [120, 80, 200, 180]},
        {"class": "FireExtinguisher", "confidence": 0.76, "bbox": [350, 120, 420, 280]}
      ]
    },
    {
      "image": "emergency_section.jpg", 
      "objects": [
        {"class": "FirstAidBox", "confidence": 0.82, "bbox": [90, 150, 160, 200]},
        {"class": "EmergencyPhone", "confidence": 0.91, "bbox": [280, 90, 340, 160]},
        {"class": "FireAlarm", "confidence": 0.74, "bbox": [450, 60, 510, 120]}
      ]
    }
  ],
  "falcon_info": {
    "digital_twin_benefits": [
      "Simulate real-world conditions (lighting, occlusions)",
      "Train AI models without relying on real-world data collection", 
      "Enable reproducible and scalable experimentation",
      "Generate 100% accurate annotation labels automatically"
    ],
    "update_process": [
      "Monitor model performance in deployment",
      "Identify edge cases and failure scenarios", 
      "Generate new synthetic scenarios in Falcon",
      "Retrain model with expanded dataset",
      "Deploy updated model seamlessly"
    ]
  }
};

// Global variables
let simulationInterval = null;
let currentSimulationImage = 0;
let classPerformanceChart = null;
let trainingProgressChart = null;

// DOM elements
const navLinks = document.querySelectorAll('.nav-link');
const sections = document.querySelectorAll('.section');
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const detectionResults = document.getElementById('detectionResults');
const detectionCanvas = document.getElementById('detectionCanvas');
const detectionsList = document.getElementById('detectionsList');
const resetDemo = document.getElementById('resetDemo');
const startSimulation = document.getElementById('startSimulation');
const stopSimulation = document.getElementById('stopSimulation');
const simulationStatus = document.getElementById('simulationStatus');
const simulationText = document.getElementById('simulationText');
const simulationCanvas = document.getElementById('simulationCanvas');
const feedTimestamp = document.getElementById('feedTimestamp');
const alertsList = document.getElementById('alertsList');

// Initialize app
document.addEventListener('DOMContentLoaded', function() {
    initializeNavigation();
    populateSafetyObjects();
    populateFalconInfo();
    initializeDemo();
    initializeSimulation();
    initializeCharts();
});

// Navigation functionality
function initializeNavigation() {
    navLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const targetSection = this.dataset.section;
            showSection(targetSection);
            
            // Update active nav link
            navLinks.forEach(l => l.classList.remove('active'));
            this.classList.add('active');
        });
    });
}

function showSection(sectionId) {
    sections.forEach(section => {
        section.classList.remove('active');
    });
    
    const targetSection = document.getElementById(sectionId);
    if (targetSection) {
        targetSection.classList.add('active');
    }
}

// Populate safety objects
function populateSafetyObjects() {
    const objectsGrid = document.getElementById('objectsGrid');
    
    appData.safety_objects.forEach(obj => {
        const objectCard = document.createElement('div');
        objectCard.className = 'object-card';
        
        objectCard.innerHTML = `
            <div class="object-header">
                <div class="object-color" style="background-color: ${obj.color}"></div>
                <h3 class="object-name">${obj.name}</h3>
            </div>
            <p class="object-description">${obj.description}</p>
            <span class="object-importance importance-${obj.importance.toLowerCase()}">${obj.importance}</span>
        `;
        
        objectsGrid.appendChild(objectCard);
    });
}

// Demo functionality
function initializeDemo() {
    // Upload area click handler
    uploadArea.addEventListener('click', () => {
        imageInput.click();
    });
    
    // Drag and drop handlers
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
            handleImageUpload(files[0]);
        }
    });
    
    // File input handler
    imageInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleImageUpload(e.target.files[0]);
        }
    });
    
    // Reset demo handler
    resetDemo.addEventListener('click', () => {
        resetDemoInterface();
    });
}

function handleImageUpload(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select a valid image file');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = function(e) {
        processUploadedImage(e.target.result);
    };
    reader.readAsDataURL(file);
}

function processUploadedImage(imageSrc) {
    const img = new Image();
    img.onload = function() {
        // Setup canvas
        const ctx = detectionCanvas.getContext('2d');
        const maxWidth = 600;
        const maxHeight = 400;
        
        let { width, height } = img;
        
        // Scale image to fit canvas
        if (width > maxWidth || height > maxHeight) {
            const ratio = Math.min(maxWidth / width, maxHeight / height);
            width *= ratio;
            height *= ratio;
        }
        
        detectionCanvas.width = width;
        detectionCanvas.height = height;
        
        // Draw image
        ctx.drawImage(img, 0, 0, width, height);
        
        // Simulate detection
        setTimeout(() => {
            simulateDetection(ctx, width, height);
            showDetectionResults();
        }, 1000);
    };
    img.src = imageSrc;
}

function simulateDetection(ctx, canvasWidth, canvasHeight) {
    // Generate random detections based on sample data
    const sampleDetection = appData.sample_detections[Math.floor(Math.random() * appData.sample_detections.length)];
    const detections = [];
    
    sampleDetection.objects.forEach(obj => {
        // Scale bounding box to canvas size
        const scaleX = canvasWidth / 500; // Assuming original image was 500px wide
        const scaleY = canvasHeight / 300; // Assuming original image was 300px tall
        
        const [x, y, x2, y2] = obj.bbox;
        const scaledBbox = [
            Math.max(0, x * scaleX),
            Math.max(0, y * scaleY),
            Math.min(canvasWidth, x2 * scaleX),
            Math.min(canvasHeight, y2 * scaleY)
        ];
        
        // Find object info
        const objectInfo = appData.safety_objects.find(o => o.name === obj.class);
        
        if (objectInfo) {
            detections.push({
                ...obj,
                bbox: scaledBbox,
                color: objectInfo.color
            });
            
            // Draw bounding box
            drawBoundingBox(ctx, scaledBbox, objectInfo.color, obj.class, obj.confidence);
        }
    });
    
    // Update detections list
    updateDetectionsList(detections);
}

function drawBoundingBox(ctx, bbox, color, className, confidence) {
    const [x1, y1, x2, y2] = bbox;
    const width = x2 - x1;
    const height = y2 - y1;
    
    // Draw rectangle
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, width, height);
    
    // Draw label background
    const label = `${className} (${(confidence * 100).toFixed(1)}%)`;
    ctx.font = '12px Arial';
    const textWidth = ctx.measureText(label).width;
    
    ctx.fillStyle = color;
    ctx.fillRect(x1, y1 - 20, textWidth + 10, 20);
    
    // Draw label text
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, x1 + 5, y1 - 5);
}

function updateDetectionsList(detections) {
    detectionsList.innerHTML = '';
    
    detections.forEach(detection => {
        const detectionItem = document.createElement('div');
        detectionItem.className = 'detection-item';
        
        detectionItem.innerHTML = `
            <div class="detection-info">
                <div class="detection-color" style="background-color: ${detection.color}"></div>
                <span class="detection-name">${detection.class}</span>
            </div>
            <span class="detection-confidence">${(detection.confidence * 100).toFixed(1)}%</span>
        `;
        
        detectionsList.appendChild(detectionItem);
    });
}

function showDetectionResults() {
    uploadArea.classList.add('hidden');
    detectionResults.classList.remove('hidden');
}

function resetDemoInterface() {
    uploadArea.classList.remove('hidden');
    detectionResults.classList.add('hidden');
    imageInput.value = '';
    detectionsList.innerHTML = '';
}

// Simulation functionality
function initializeSimulation() {
    startSimulation.addEventListener('click', startLiveSimulation);
    stopSimulation.addEventListener('click', stopLiveSimulation);
}

function startLiveSimulation() {
    simulationStatus.classList.add('active');
    simulationText.textContent = 'Simulation Running';
    startSimulation.disabled = true;
    stopSimulation.disabled = false;
    
    // Setup simulation canvas
    const ctx = simulationCanvas.getContext('2d');
    simulationCanvas.width = 500;
    simulationCanvas.height = 300;
    
    // Start simulation loop
    simulationInterval = setInterval(() => {
        updateSimulationFeed(ctx);
    }, 3000);
    
    // Initial frame
    updateSimulationFeed(ctx);
}

function stopLiveSimulation() {
    simulationStatus.classList.remove('active');
    simulationText.textContent = 'Simulation Stopped';
    startSimulation.disabled = false;
    stopSimulation.disabled = true;
    
    if (simulationInterval) {
        clearInterval(simulationInterval);
        simulationInterval = null;
    }
    
    // Clear alerts
    alertsList.innerHTML = '<div class="alert-message">System ready for monitoring</div>';
}

function updateSimulationFeed(ctx) {
    // Update timestamp
    const now = new Date();
    feedTimestamp.textContent = now.toTimeString().split(' ')[0];
    
    // Draw simulated space station environment
    drawSimulatedEnvironment(ctx);
    
    // Simulate random detection
    const sampleDetection = appData.sample_detections[currentSimulationImage % appData.sample_detections.length];
    currentSimulationImage++;
    
    // Add random variations to detections
    const simulatedObjects = sampleDetection.objects.map(obj => {
        const objectInfo = appData.safety_objects.find(o => o.name === obj.class);
        return {
            ...obj,
            confidence: Math.max(0.6, obj.confidence + (Math.random() - 0.5) * 0.2),
            color: objectInfo?.color || '#1FB8CD'
        };
    });
    
    // Draw detections on canvas
    simulatedObjects.forEach(obj => {
        drawBoundingBox(ctx, obj.bbox, obj.color, obj.class, obj.confidence);
    });
    
    // Update alerts
    updateSimulationAlerts(simulatedObjects);
}

function drawSimulatedEnvironment(ctx) {
    // Clear canvas
    ctx.fillStyle = '#0D1117';
    ctx.fillRect(0, 0, 500, 300);
    
    // Draw simulated space station interior
    ctx.fillStyle = '#21262D';
    
    // Draw walls
    ctx.fillRect(0, 0, 500, 20);
    ctx.fillRect(0, 280, 500, 20);
    ctx.fillRect(0, 0, 20, 300);
    ctx.fillRect(480, 0, 20, 300);
    
    // Draw some panels and equipment outlines
    ctx.strokeStyle = '#1FB8CD';
    ctx.lineWidth = 1;
    
    // Control panels
    ctx.strokeRect(50, 50, 80, 60);
    ctx.strokeRect(350, 40, 100, 80);
    
    // Equipment mounts
    ctx.strokeRect(150, 180, 60, 80);
    ctx.strokeRect(300, 150, 70, 100);
    
    // Add some text labels
    ctx.fillStyle = '#8B949E';
    ctx.font = '10px Arial';
    ctx.fillText('Station Corridor Alpha-7', 10, 15);
    ctx.fillText('Safety Monitor: ACTIVE', 350, 15);
}

function updateSimulationAlerts(detections) {
    alertsList.innerHTML = '';
    
    const alertMessages = [];
    
    detections.forEach(detection => {
        const objectInfo = appData.safety_objects.find(o => o.name === detection.class);
        
        if (detection.confidence < 0.7) {
            alertMessages.push({
                type: 'warning',
                message: `Low confidence detection: ${detection.class} (${(detection.confidence * 100).toFixed(1)}%)`
            });
        } else if (objectInfo?.importance === 'Critical') {
            alertMessages.push({
                type: 'success',
                message: `${detection.class} detected and monitored`
            });
        }
    });
    
    if (alertMessages.length === 0) {
        alertMessages.push({
            type: 'success',
            message: 'All safety equipment properly detected'
        });
    }
    
    alertMessages.forEach(alert => {
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert-message ${alert.type}`;
        alertDiv.textContent = alert.message;
        alertsList.appendChild(alertDiv);
    });
}

// Charts functionality
function initializeCharts() {
    createClassPerformanceChart();
    createTrainingProgressChart();
}

function createClassPerformanceChart() {
    const ctx = document.getElementById('classPerformanceChart').getContext('2d');
    
    const labels = appData.class_performance.map(item => item.class);
    const precisionData = appData.class_performance.map(item => (item.precision * 100).toFixed(1));
    const recallData = appData.class_performance.map(item => (item.recall * 100).toFixed(1));
    const f1Data = appData.class_performance.map(item => (item.f1 * 100).toFixed(1));
    
    classPerformanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Precision (%)',
                    data: precisionData,
                    backgroundColor: '#1FB8CD',
                    borderColor: '#1FB8CD',
                    borderWidth: 1
                },
                {
                    label: 'Recall (%)',
                    data: recallData,
                    backgroundColor: '#FFC185',
                    borderColor: '#FFC185',
                    borderWidth: 1
                },
                {
                    label: 'F1 Score (%)',
                    data: f1Data,
                    backgroundColor: '#B4413C',
                    borderColor: '#B4413C',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#F0F6FC'
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: {
                        color: '#21262D'
                    },
                    ticks: {
                        color: '#8B949E'
                    }
                },
                x: {
                    grid: {
                        color: '#21262D'
                    },
                    ticks: {
                        color: '#8B949E',
                        maxRotation: 45
                    }
                }
            }
        }
    });
}

function createTrainingProgressChart() {
    const ctx = document.getElementById('trainingProgressChart').getContext('2d');
    
    // Generate simulated training progress data
    const epochs = Array.from({length: 100}, (_, i) => i + 1);
    const trainLoss = epochs.map(epoch => {
        const baseValue = 1.2;
        const decay = Math.exp(-epoch / 30);
        const noise = (Math.random() - 0.5) * 0.1;
        return Math.max(0.1, baseValue * decay + noise);
    });
    
    const valLoss = epochs.map((epoch, i) => {
        return trainLoss[i] + Math.random() * 0.2;
    });
    
    trainingProgressChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: epochs.filter((_, i) => i % 10 === 0), // Show every 10th epoch
            datasets: [
                {
                    label: 'Training Loss',
                    data: trainLoss.filter((_, i) => i % 10 === 0),
                    borderColor: '#1FB8CD',
                    backgroundColor: 'rgba(31, 184, 205, 0.1)',
                    tension: 0.4,
                    fill: false
                },
                {
                    label: 'Validation Loss',
                    data: valLoss.filter((_, i) => i % 10 === 0),
                    borderColor: '#FFC185',
                    backgroundColor: 'rgba(255, 193, 133, 0.1)',
                    tension: 0.4,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: '#F0F6FC'
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: '#21262D'
                    },
                    ticks: {
                        color: '#8B949E'
                    }
                },
                x: {
                    grid: {
                        color: '#21262D'
                    },
                    ticks: {
                        color: '#8B949E'
                    }
                }
            }
        }
    });
}

// Populate Falcon integration info
function populateFalconInfo() {
    const benefitsList = document.getElementById('benefitsList');
    const pipelineSteps = document.getElementById('pipelineSteps');
    
    // Populate benefits
    appData.falcon_info.digital_twin_benefits.forEach(benefit => {
        const li = document.createElement('li');
        li.textContent = benefit;
        benefitsList.appendChild(li);
    });
    
    // Populate pipeline steps
    appData.falcon_info.update_process.forEach((step, index) => {
        const stepDiv = document.createElement('div');
        stepDiv.className = 'pipeline-step';
        
        stepDiv.innerHTML = `
            <div class="step-number">${index + 1}</div>
            <div class="step-text">${step}</div>
        `;
        
        pipelineSteps.appendChild(stepDiv);
    });
}

// Utility functions
function formatNumber(num, decimals = 1) {
    return parseFloat(num).toFixed(decimals);
}

function getRandomColor() {
    const colors = ['#1FB8CD', '#FFC185', '#B4413C', '#ECEBD5', '#5D878F', '#DB4545', '#D2BA4C', '#964325', '#944454', '#13343B'];
    return colors[Math.floor(Math.random() * colors.length)];
}

// Export functions for potential testing
window.SpaceStationApp = {
    showSection,
    startLiveSimulation,
    stopLiveSimulation,
    handleImageUpload,
    resetDemoInterface
};