import os
import uuid
from flask import Flask, request, jsonify, send_from_directory, render_template

from analyzer import RootAnatomyAnalyzer, DATASET_DIR

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB max upload
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.after_request
def add_no_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

analyzer = RootAnatomyAnalyzer()

ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Bộ ảnh mẫu lấy trực tiếp từ thư mục testpic của dự án
TESTPIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'testpic'))

SAMPLE_IMAGES = [
    {
        'id': '300032',
        'filename': '300032.jpg',
        'title': 'Ảnh mẫu 300032',
        'subtitle': '300032.jpg · Thư mục testpic',
        'description': 'Ảnh mặt cắt ngang rễ cây 300032 trong thư mục testpic.',
        'path': os.path.join(TESTPIC_DIR, '300032.jpg'),
    },
    {
        'id': '300101',
        'filename': '300101.jpg',
        'title': 'Ảnh mẫu 300101',
        'subtitle': '300101.jpg · Thư mục testpic',
        'description': 'Ảnh mặt cắt ngang rễ cây 300101 trong thư mục testpic.',
        'path': os.path.join(TESTPIC_DIR, '300101.jpg'),
    },
    {
        'id': '300162',
        'filename': '300162.jpg',
        'title': 'Ảnh mẫu 300162',
        'subtitle': '300162.jpg · Thư mục testpic',
        'description': 'Ảnh mặt cắt ngang rễ cây 300162 trong thư mục testpic.',
        'path': os.path.join(TESTPIC_DIR, '300162.jpg'),
    },
]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health():
    if analyzer.pytorch_model is not None:
        device_str = "GPU CUDA" if analyzer.pytorch_device and analyzer.pytorch_device.type == "cuda" else "CPU"
        model_st = f"Faster R-CNN PyTorch ({device_str})"
    else:
        model_st = "Chưa nạp được mô hình PyTorch (Không sử dụng nguồn dự phòng / dữ liệu giả)"

    return jsonify({
        'status': 'ok',
        'service': 'DL-RootAnatomy Backend',
        'architecture': '3-tier (Frontend - Backend - DL-RootAnatomy)',
        'model_status': model_st,
        'model_loaded': analyzer.pytorch_model is not None
    })

@app.route('/api/samples', methods=['GET'])
def get_samples():
    available = []
    for s in SAMPLE_IMAGES:
        if os.path.exists(s['path']):
            available.append({
                'id': s['id'],
                'filename': s['filename'],
                'title': s['title'],
                'subtitle': s.get('subtitle', ''),
                'description': s['description'],
                'url': f"/api/sample-image/{s['filename']}"
            })
    return jsonify({'success': True, 'samples': available})

@app.route('/api/sample-image/<filename>')
def get_sample_image(filename):
    for s in SAMPLE_IMAGES:
        if s['filename'] == filename and os.path.exists(s['path']):
            directory = os.path.dirname(s['path'])
            return send_from_directory(directory, filename)
    candidate = os.path.join(TESTPIC_DIR, filename)
    if os.path.isfile(candidate):
        return send_from_directory(TESTPIC_DIR, filename)
    return jsonify({'success': False, 'error': 'Không tìm thấy ảnh mẫu trong testpic'}), 404

@app.route('/api/predict', methods=['POST'])
def predict():
    # Kiểm tra xem có tệp tải lên không (TC1, TC2, FR3)
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'Yêu cầu không có tệp đính kèm. Vui lòng chọn một ảnh.'
        }), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'Chưa có tệp nào được chọn. Vui lòng chọn ảnh mặt cắt rễ cây.'
        }), 400

    # Kiểm tra tính hợp lệ của định dạng tệp (TC2: Chọn tệp không hợp lệ -> Có thông báo lỗi)
    if not allowed_file(file.filename):
        ext = file.filename.rsplit('.', 1)[1] if '.' in file.filename else 'không rõ'
        return jsonify({
            'success': False,
            'error': f"Định dạng tệp '.{ext}' không hợp lệ! Vui lòng chỉ chọn các tệp ảnh hợp lệ (.jpg, .jpeg, .png, .bmp, .tif)."
        }), 400

    try:
        # Lưu tệp tạm thời
        unique_name = f"{uuid.uuid4().hex}_{file.filename}"
        save_path = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(save_path)

        # Gọi bộ phân tích hình ảnh DL-RootAnatomy (FR3, FR4, FR5, TC3, TC4)
        result = analyzer.analyze_image(save_path, orig_filename=file.filename)
        
        # Xóa file tạm sau khi phân tích
        if os.path.exists(save_path):
            os.remove(save_path)

        result['filename'] = file.filename
        return jsonify(result)

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f"Đã xảy ra lỗi trong quá trình xử lý ảnh: {str(e)}"
        }), 500

if __name__ == '__main__':
    import sys
    try:
        if sys.platform == 'win32':
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    print("Khoi dong DL-RootAnatomy Web Server tai http://127.0.0.1:5000 ...")
    app.run(host='127.0.0.1', port=5000, debug=False)
