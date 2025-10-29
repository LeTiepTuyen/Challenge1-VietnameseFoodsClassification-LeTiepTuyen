"""
Vietnamese Food Classifier - Flask Application
Phân loại 3 món ăn Việt Nam: Bánh Mì, Bánh Bèo, Cơm Tấm
"""

from flask import Flask, render_template, request, jsonify, url_for, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
import os
import uuid
import time
from datetime import datetime

# Import TensorFlow/Keras
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import img_to_array, load_img
    import tensorflow as tf
    # Tắt GPU để tránh lỗi memory (optional)
    tf.config.set_visible_devices([], 'GPU')
    TF_AVAILABLE = True
    print("✓ TensorFlow imported successfully")
except Exception as e:
    print(f"✗ TensorFlow import failed: {e}")
    print("Please install: pip install tensorflow")
    TF_AVAILABLE = False
    load_model = None
    img_to_array = None
    load_img = None

# Flask app configuration
app = Flask(__name__, static_folder='static', template_folder='templates')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB upload
app.config['JSON_AS_ASCII'] = False  # Hỗ trợ tiếng Việt

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
MODEL_PATH = os.path.join(BASE_DIR, 'vietnamese_food_classifier.h5')

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

# Create upload folder if not exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print(f"✓ Created uploads folder: {UPLOAD_FOLDER}")

# Global model variable
model = None

# CLASS NAMES - QUAN TRỌNG: Phải theo thứ tự ALPHABET!
# ImageDataGenerator đọc folder theo thứ tự chữ cái (a-z)
# Thứ tự: Banh beo -> Banh mi -> Com tam
CLASS_NAMES = ['Banh beo', 'Banh mi', 'Com tam']

# Model configuration (PHẢI GIỐNG khi train)
IMG_HEIGHT = 150
IMG_WIDTH = 150


def allowed_file(filename):
    """Kiểm tra file có phải định dạng ảnh hợp lệ không"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_ml_model():
    """Load model TensorFlow từ file .h5"""
    global model
    
    if not TF_AVAILABLE:
        print("✗ TensorFlow not available")
        return False
    
    if model is not None:
        return True
    
    try:
        if not os.path.exists(MODEL_PATH):
            print(f"✗ Model file not found: {MODEL_PATH}")
            return False
        
        print(f"⏳ Loading model from: {MODEL_PATH}")
        model = load_model(MODEL_PATH, compile=False)
        print(f"✓ Model loaded successfully!")
        print(f"✓ Model input shape: {model.input_shape}")
        print(f"✓ Model output shape: {model.output_shape}")
        print(f"✓ Classes: {CLASS_NAMES}")
        return True
    
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        model = None
        return False


def preprocess_image(image_path):
    """
    Tiền xử lý ảnh trước khi đưa vào model
    - Load ảnh
    - Resize về kích thước model cần
    - Normalize pixel values về [0, 1]
    - Expand dimensions để match input shape
    """
    try:
        # Load và resize ảnh
        img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        
        # Convert sang array và normalize
        img_array = img_to_array(img)
        img_array = img_array / 255.0  # Normalize về [0, 1]
        
        # Expand dimensions: (150, 150, 3) -> (1, 150, 150, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    except Exception as e:
        print(f"✗ Error preprocessing image: {e}")
        return None


def predict_food(image_path):
    """
    Dự đoán món ăn từ ảnh
    Returns: (prediction_label, probabilities_list, class_names_list)
    """
    # Load model nếu chưa load
    if not load_ml_model():
        return None, None, None
    
    try:
        # Preprocess ảnh
        img_array = preprocess_image(image_path)
        if img_array is None:
            return None, None, None
        
        # Predict
        print(f"⏳ Predicting for image: {os.path.basename(image_path)}")
        predictions = model.predict(img_array, verbose=0)
        
        # predictions shape: (1, num_classes)
        probabilities = predictions[0]  # Get first (and only) prediction
        
        # Apply softmax if needed (để đảm bảo tổng = 1)
        probabilities = np.array(probabilities)
        
        # Kiểm tra nếu model chưa có softmax
        if not np.allclose(np.sum(probabilities), 1.0, atol=1e-2):
            print("⚠ Applying softmax to predictions")
            exp_preds = np.exp(probabilities - np.max(probabilities))
            probabilities = exp_preds / np.sum(exp_preds)
        
        # Lấy predicted class
        predicted_class_idx = np.argmax(probabilities)
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = probabilities[predicted_class_idx] * 100
        
        # Convert probabilities to list
        probs_list = probabilities.tolist()
        
        # Debug info
        print(f"✓ Prediction: {predicted_class} ({confidence:.2f}%)")
        print(f"✓ Probabilities: {dict(zip(CLASS_NAMES, [f'{p*100:.2f}%' for p in probabilities]))}")
        
        return predicted_class, probs_list, CLASS_NAMES
    
    except Exception as e:
        print(f"✗ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def save_uploaded_image(file_storage):
    """
    Lưu file upload với tên duy nhất
    Returns: (filename, filepath)
    """
    try:
        # Lấy tên file gốc
        original_filename = file_storage.filename if hasattr(file_storage, 'filename') else ''
        
        # Tạo tên file unique với timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_id = uuid.uuid4().hex[:8]
        
        if original_filename and allowed_file(original_filename):
            # Giữ extension gốc
            ext = original_filename.rsplit('.', 1)[1].lower()
            filename = f"{timestamp}_{unique_id}.{ext}"
        else:
            # Default là .jpg nếu không có extension
            filename = f"{timestamp}_{unique_id}.jpg"
        
        # Secure filename
        filename = secure_filename(filename)
        
        # Full path
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        
        # Save file
        file_storage.save(filepath)
        print(f"✓ Image saved: {filename}")
        
        return filename, filepath
    
    except Exception as e:
        print(f"✗ Error saving image: {e}")
        return None, None


# ==================== FLASK ROUTES ====================

@app.route('/', methods=['GET'])
def index():
    """Render trang chủ"""
    model_name = os.path.basename(MODEL_PATH)
    model_exists = os.path.exists(MODEL_PATH)
    
    return render_template('index.html', 
                         model_name=model_name,
                         model_exists=model_exists)


@app.route('/', methods=['POST'])
def upload_and_predict():
    """
    Upload ảnh và predict món ăn
    Accepts: multipart/form-data với 'file' field
    Returns: JSON với prediction results
    """
    try:
        # Kiểm tra file trong request
        if 'file' not in request.files:
            return jsonify({'error': 'Không có file được upload'}), 400
        
        file = request.files['file']
        
        # Kiểm tra file có nội dung
        if file.filename == '':
            return jsonify({'error': 'File rỗng'}), 400
        
        # Save file
        filename, filepath = save_uploaded_image(file)
        
        if filename is None:
            return jsonify({'error': 'Không thể lưu file'}), 500
        
        # Predict
        predicted_class, probabilities, classes = predict_food(filepath)
        
        if predicted_class is None:
            return jsonify({'error': 'Không thể phân loại ảnh. Model có thể chưa được load.'}), 500
        
        # Return results
        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'probabilities': probabilities,
            'classes': classes,
            'file_path': url_for('uploaded_file', filename=filename),
            'confidence': max(probabilities) * 100
        })
    
    except Exception as e:
        print(f"✗ Error in upload_and_predict: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Lỗi server: {str(e)}'}), 500


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded images"""
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'tensorflow_available': TF_AVAILABLE,
        'model_loaded': model is not None,
        'model_path': MODEL_PATH,
        'model_exists': os.path.exists(MODEL_PATH),
        'classes': CLASS_NAMES
    })


# ==================== STARTUP ====================

def startup_info():
    """Print startup information"""
    print("\n" + "="*60)
    print("🍜 VIETNAMESE FOOD CLASSIFIER")
    print("="*60)
    print(f"Model path: {MODEL_PATH}")
    print(f"Model exists: {os.path.exists(MODEL_PATH)}")
    print(f"TensorFlow available: {TF_AVAILABLE}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print("="*60 + "\n")


if __name__ == '__main__':
    startup_info()
    
    # Pre-load model at startup
    if TF_AVAILABLE:
        load_ml_model()
    
    # Run Flask app
    print("🚀 Starting Flask server...")
    app.run(
        host='127.0.0.1',
        port=8080,
        debug=False,
        use_reloader=False,
        threaded=True
    )
