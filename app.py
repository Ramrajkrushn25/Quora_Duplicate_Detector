from flask import Flask, request, render_template, jsonify
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout, Bidirectional, LayerNormalization, BatchNormalization, concatenate
from tensorflow.keras.metrics import Precision, Recall, AUC
from tensorflow.keras.utils import custom_object_scope
from tensorflow.keras.optimizers import Adam
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import os

app = Flask(__name__)

# Global variables
model = None
tokenizer = None
stemmer = SnowballStemmer("english")
stop_words = set(stopwords.words('english'))
MAX_LENGTH = 128

# Model paths
MODEL_PATHS = [
    'best_quora_model.h5',
    'final_quora_model.h5',
]
TOKENIZER_PATH = 'tokenizer/tokenizer.pkl'

# ==================================
# ✅ CUSTOM LAYERS (must match training exactly)
# ==================================
class NotEqual(tf.keras.layers.Layer):
    def __init__(self, value=0, **kwargs):
        super(NotEqual, self).__init__(**kwargs)
        self.value = value

    def call(self, inputs):
        return tf.not_equal(inputs, self.value)

    def get_config(self):
        config = super().get_config()
        config.update({'value': self.value})
        return config

# ==================================
# ✅ MODEL ARCHITECTURE (must match training exactly)
# ==================================
def create_siamese_lstm_model(vocab_size, max_length, embedding_dim=300):
    """Create the exact same Siamese LSTM model used during training"""
    
    # Input layers for both questions
    input1 = Input(shape=(max_length,), name='question1_input')
    input2 = Input(shape=(max_length,), name='question2_input')

    # Shared embedding layer
    embedding_layer = Embedding(
        input_dim=vocab_size + 1,  # +1 for 0 padding
        output_dim=embedding_dim,
        input_length=max_length,
        mask_zero=True,
        name='shared_embedding',
        embeddings_initializer='uniform'
    )

    # Shared BiLSTM layer
    lstm_layer = Bidirectional(
        LSTM(
            128,
            return_sequences=False,
            name='shared_lstm',
            dropout=0.2,
            recurrent_dropout=0.2
        )
    )

    # Process both questions
    embedded1 = embedding_layer(input1)
    embedded2 = embedding_layer(input2)

    lstm_out1 = lstm_layer(embedded1)
    lstm_out2 = lstm_layer(embedded2)

    # Layer normalization
    normalized1 = LayerNormalization(name='norm_1')(lstm_out1)
    normalized2 = LayerNormalization(name='norm_2')(lstm_out2)

    # Combine both outputs
    combined = concatenate([normalized1, normalized2], name='combined_features')

    # Dense layers
    x = Dense(256, activation='relu', name='dense_1')(combined)
    x = BatchNormalization(name='batch_norm_1')(x)
    x = Dropout(0.3, name='dropout_1')(x)

    x = Dense(128, activation='relu', name='dense_2')(x)
    x = BatchNormalization(name='batch_norm_2')(x)
    x = Dropout(0.2, name='dropout_2')(x)

    x = Dense(64, activation='relu', name='dense_3')(x)
    x = BatchNormalization(name='batch_norm_3')(x)
    x = Dropout(0.1, name='dropout_3')(x)

    # Output layer
    output = Dense(1, activation='sigmoid', name='output')(x)

    # Build model
    model = Model(inputs=[input1, input2], outputs=output, name='Siamese_LSTM_Duplicate_Detector')

    # Compile with same settings as training
    optimizer = Adam(learning_rate=1e-3)
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            Precision(name='precision'),
            Recall(name='recall'),
            AUC(name='auc')
        ]
    )

    return model

def load_artifacts():
    """Load model and tokenizer"""
    global model, tokenizer
    
    print("=" * 60)
    print("🚀 LOADING QUORA QUESTION PAIRS MODEL")
    print("=" * 60)
    
    # Load tokenizer first
    try:
        print("🔄 Loading tokenizer...")
        with open(TOKENIZER_PATH, 'rb') as f:
            tokenizer = pickle.load(f)
        vocab_size = len(tokenizer.word_index)
        print(f"✅ Tokenizer loaded! Vocabulary: {vocab_size} words")
    except Exception as e:
        print(f"❌ Tokenizer failed: {e}")
        raise Exception("Tokenizer loading failed")
    
    # Try different loading strategies
    model = None
    
    for model_path in MODEL_PATHS:
        if os.path.exists(model_path):
            print(f"\n🔄 Attempting to load: {model_path}")
            model = try_load_model(model_path, vocab_size)
            if model is not None:
                print(f"🎉 SUCCESS: Loaded {model_path}")
                break
    
    if model is None:
        print("💥 CRITICAL: All model files failed to load")
        raise Exception("No usable model found")
    
    print(f"🔧 Model inputs: {[inp.name for inp in model.inputs]}")
    print(f"🔧 Model output: {model.output.name}")
    
    # Test the model
    test_loaded_model()

def try_load_model(model_path, vocab_size):
    """Try different strategies to load the model"""
    
    # Define custom objects exactly as in training
    custom_objects = {
        "NotEqual": NotEqual,
        "Precision": Precision,
        "Recall": Recall,
        "AUC": AUC,
        "LayerNormalization": LayerNormalization,
        "BatchNormalization": BatchNormalization
    }
    
    strategies = [
        # Strategy 1: Load full model with custom objects
        {
            'name': 'Load full model',
            'function': load_full_model,
            'args': (model_path, custom_objects)
        },
        # Strategy 2: Rebuild architecture and load weights
        {
            'name': 'Rebuild and load weights',
            'function': rebuild_and_load_weights,
            'args': (model_path, vocab_size)
        },
        # Strategy 3: Load with custom_object_scope
        {
            'name': 'Load with custom_object_scope',
            'function': load_with_scope,
            'args': (model_path, custom_objects)
        }
    ]
    
    for strategy in strategies:
        try:
            print(f"   Trying: {strategy['name']}")
            model = strategy['function'](*strategy['args'])
            if model is not None:
                return model
        except Exception as e:
            print(f"      ❌ Failed: {strategy['name']} - {str(e)}")
            continue
    
    return None

def load_full_model(model_path, custom_objects):
    """Load full saved model"""
    return load_model(model_path, custom_objects=custom_objects, compile=True)

def load_with_scope(model_path, custom_objects):
    """Load model using custom_object_scope"""
    with custom_object_scope(custom_objects):
        return load_model(model_path, compile=True)

def rebuild_and_load_weights(model_path, vocab_size):
    """Rebuild model architecture and load weights"""
    print("   🔨 Rebuilding model architecture...")
    rebuilt_model = create_siamese_lstm_model(
        vocab_size=vocab_size,
        max_length=MAX_LENGTH,
        embedding_dim=300
    )
    
    # Load weights
    rebuilt_model.load_weights(model_path)
    print("   ✅ Weights loaded successfully!")
    return rebuilt_model

def test_loaded_model():
    """Test the loaded model with sample predictions"""
    print("\n🧪 TESTING LOADED MODEL...")
    
    test_cases = [
        ("What is machine learning?", "What is ML?"),
        ("How to learn Python?", "Best way to learn Python programming?"),
        ("What is AI?", "What is artificial intelligence?"),
        ("How to cook pasta?", "What is quantum physics?"),
    ]
    
    for i, (q1, q2) in enumerate(test_cases, 1):
        try:
            inputs = prepare_inputs(q1, q2)
            prediction = model.predict(inputs, verbose=0)
            probability = float(prediction[0][0])
            status = "DUPLICATE" if probability > 0.5 else "NOT DUPLICATE"
            print(f"   Test {i}: {probability:.4f} → {status}")
        except Exception as e:
            print(f"   ❌ Test {i} failed: {e}")

# ==================================
# ✅ TEXT PREPROCESSING (must match training)
# ==================================
def clean_text(text):
    """Clean and preprocess text - same as training"""
    if isinstance(text, float) or text is None:
        return ""
    
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s\.\?\!]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords_and_stem(text):
    """Remove stopwords and apply stemming - same as training"""
    if not text or text.strip() == "":
        return ""
    
    tokens = text.split()
    filtered_tokens = [stemmer.stem(word) for word in tokens 
                      if word not in stop_words and len(word) > 2]
    return ' '.join(filtered_tokens)

def preprocess_pipeline(text):
    """Complete preprocessing pipeline - same as training"""
    try:
        cleaned = clean_text(text)
        processed = remove_stopwords_and_stem(cleaned)
        return processed if processed else cleaned
    except Exception as e:
        print(f"Warning: Error in preprocessing: {e}")
        return ""

def prepare_inputs(question1, question2):
    """Prepare inputs for model prediction - same as training"""
    if tokenizer is None:
        raise Exception("Tokenizer not loaded")
    
    # Preprocess questions (same pipeline as training)
    q1_clean = preprocess_pipeline(question1)
    q2_clean = preprocess_pipeline(question2)
    
    # Convert to sequences using the same tokenizer
    q1_seq = tokenizer.texts_to_sequences([q1_clean])
    q2_seq = tokenizer.texts_to_sequences([q2_clean])
    
    # Pad sequences (same parameters as training)
    q1_padded = pad_sequences(q1_seq, maxlen=MAX_LENGTH, padding='post', truncating='post')
    q2_padded = pad_sequences(q2_seq, maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    return [q1_padded, q2_padded]

# ==================================
# ✅ FLASK ROUTES
# ==================================
@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    try:
        # Get JSON data
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        question1 = data.get('question1', '').strip()
        question2 = data.get('question2', '').strip()
        
        if not question1 or not question2:
            return jsonify({'error': 'Please provide both question1 and question2'}), 400
        
        print(f"🔍 Predicting: '{question1}' vs '{question2}'")
        
        # Prepare inputs and predict
        inputs = prepare_inputs(question1, question2)
        prediction = model.predict(inputs, verbose=0)
        probability = float(prediction[0][0])
        
        # Determine result
        is_duplicate = probability > 0.5
        status = "Duplicate" if is_duplicate else "Not Duplicate"
        confidence = probability if is_duplicate else 1 - probability
        
        response = {
            'question1': question1,
            'question2': question2,
            'is_duplicate': is_duplicate,
            'similarity_score': round(probability, 4),
            'prediction': status,
            'confidence': round(confidence, 4),
            'confidence_percentage': f"{confidence:.1%}",
            'method': 'siamese_lstm',
            'message': f'Questions are {status} ({(confidence*100):.1f}% confidence)'
        }
        
        print(f"✅ Prediction: {status} (score: {probability:.4f})")
        return jsonify(response)
        
    except Exception as e:
        error_msg = f'Prediction failed: {str(e)}'
        print(f"❌ {error_msg}")
        return jsonify({'error': error_msg}), 500

@app.route('/model_status')
def model_status():
    """Model status endpoint"""
    model_files = {}
    for model_path in MODEL_PATHS:
        exists = os.path.exists(model_path)
        model_files[model_path] = {
            'exists': exists,
            'size_mb': f"{os.path.getsize(model_path) / (1024*1024):.1f}" if exists else 'N/A'
        }
    
    status = {
        'model_loaded': model is not None,
        'tokenizer_loaded': tokenizer is not None,
        'vocabulary_size': len(tokenizer.word_index) if tokenizer else 0,
        'max_sequence_length': MAX_LENGTH,
        'available_model_files': model_files,
        'model_architecture': 'Siamese LSTM'
    }
    return jsonify(status)

@app.route('/health')
def health():
    """Health check endpoint"""
    if model is None or tokenizer is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 500
    
    return jsonify({
        'status': 'healthy', 
        'model': 'loaded',
        'tokenizer': 'loaded',
        'prediction_method': 'siamese_lstm'
    })

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        data = request.get_json()
        if not data or 'pairs' not in data:
            return jsonify({'error': 'No pairs data provided'}), 400
        
        pairs = data['pairs']
        if not isinstance(pairs, list) or len(pairs) == 0:
            return jsonify({'error': 'Please provide a list of question pairs'}), 400
        
        results = []
        for i, pair in enumerate(pairs):
            try:
                q1 = pair.get('question1', '').strip()
                q2 = pair.get('question2', '').strip()
                
                if not q1 or not q2:
                    results.append({
                        'error': 'Missing question1 or question2',
                        'index': i
                    })
                    continue
                
                inputs = prepare_inputs(q1, q2)
                prediction = model.predict(inputs, verbose=0)
                probability = float(prediction[0][0])
                
                is_duplicate = probability > 0.5
                confidence = probability if is_duplicate else 1 - probability
                
                results.append({
                    'index': i,
                    'question1': q1,
                    'question2': q2,
                    'is_duplicate': is_duplicate,
                    'similarity_score': round(probability, 4),
                    'confidence': round(confidence, 4),
                    'prediction': 'Duplicate' if is_duplicate else 'Not Duplicate'
                })
                
            except Exception as e:
                results.append({
                    'error': f'Prediction failed: {str(e)}',
                    'index': i
                })
        
        return jsonify({
            'batch_results': results,
            'total_pairs': len(pairs),
            'successful_predictions': len([r for r in results if 'error' not in r])
        })
        
    except Exception as e:
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500

# ==================================
# ✅ INITIALIZATION
# ==================================
print("🚀 Starting Quora Question Pairs - Siamese LSTM Model")
print("📝 Model: Siamese LSTM with Bidirectional layers")
print("📝 Preprocessing: Custom tokenizer + stemming")

try:
    load_artifacts()
    print("\n" + "=" * 60)
    print("🌐 FLASK SERVER STARTING...")
    print("📊 Available endpoints:")
    print("   GET  /              - Home page")
    print("   POST /predict       - Single prediction")
    print("   POST /batch_predict - Batch predictions")
    print("   GET  /model_status  - Model information")
    print("   GET  /health        - Health check")
    print("=" * 60)
    print("🚀 Server ready on http://localhost:5000")
except Exception as e:
    print(f"💥 CRITICAL: {e}")
    print("❌ Application cannot start without a usable model")
    exit(1)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)