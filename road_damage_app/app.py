import base64,io,os
from flask import Flask,render_template,request,jsonify
from PIL import Image,UnidentifiedImageError
from inference import Detector,annotate
app=Flask(__name__); app.config['MAX_CONTENT_LENGTH']=8*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000
model=None
def get_model():
    global model
    if model is None: model=Detector()
    return model
def encode(im):
    b=io.BytesIO(); im.save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
def read_image():
    f=request.files.get('image')
    if not f or not f.filename: raise ValueError('Choose a JPG or PNG image.')
    with Image.open(f.stream) as im:
        if im.format not in ('JPEG','PNG') or im.width*im.height>20_000_000: raise ValueError('Use a JPG or PNG under 20 megapixels.')
        return im.convert('RGB')
@app.errorhandler(413)
def large(e):
    return render_template('index.html',error='Maximum upload size is 8 MB.'),413
@app.route('/',methods=['GET','POST'])
def index():
    if request.method=='GET': return render_template('index.html')
    try: im=read_image()
    except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombError) as e: return render_template('index.html',error='Invalid image. Upload a valid JPG or PNG.'),400
    try: rows,seconds=get_model().predict(im)
    except (FileNotFoundError,RuntimeError,KeyError,ValueError) as e:
        app.logger.exception('Model inference failed')
        return render_template('index.html',error='Model unavailable. See terminal for details.'),503
    return render_template('index.html',original=encode(im),result=encode(annotate(im,rows)),rows=rows,seconds=seconds,threshold=get_model().config['threshold'])
@app.post('/api/predict')
def api():
    try: im=read_image()
    except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombError): return jsonify(error='Invalid image'),400
    try: rows,seconds=get_model().predict(im)
    except (FileNotFoundError,RuntimeError,KeyError,ValueError):
        app.logger.exception('Model inference failed')
        return jsonify(error='Model unavailable'),503
    return jsonify(detections=rows,seconds=seconds)
if __name__=='__main__': app.run(host=os.environ.get('HOST','127.0.0.1'),port=int(os.environ.get('PORT','5000')),debug=False)
