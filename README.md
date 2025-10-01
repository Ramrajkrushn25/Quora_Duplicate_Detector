# Quora Question Pairs - Duplicate Detection 🔍🤖

A sophisticated **Siamese LSTM neural network** model that detects duplicate questions on Quora, helping to identify when multiple questions have the same intent.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue" />
  <img src="https://img.shields.io/badge/TensorFlow-2.13-orange" />
  <img src="https://img.shields.io/badge/Flask-2.3-green" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>

---

## 🚀✨ Features

- 🧬 **Siamese LSTM Architecture** — Advanced neural network for semantic similarity  
- ⚡ **Real-time Prediction API** — RESTful API for instant duplicate detection  
- 📦 **Batch Processing** — Handle multiple question pairs simultaneously  
- 🧹 **Preprocessing Pipeline** — Advanced text cleaning and stemming  
- 🌐 **Web Interface** — User-friendly interface for testing  
- 🩺 **Model Monitoring** — Health checks and status endpoints  

---

## 📊 Model Performance

| 🏷️ Parameter         | 📈 Value                      |
|----------------------|------------------------------|
| **Architecture**     | Siamese Bidirectional LSTM   |
| **Embedding Dim.**   | 300                          |
| **Vocabulary Size**  | 92,204 words                 |
| **Sequence Length**  | 128 tokens                   |
| **Training Data**    | Quora Question Pairs dataset |
| **Accuracy**         | ~85% on test set             |

---

## 🛠️ Installation

### 🧰 **Prerequisites**
- [Conda](https://docs.conda.io/en/latest/)
- Python 3.10

### 📝 **1. Clone the Repository**
```bash
git clone https://github.com/Ramrajkrushn25/Quora_Question_Pairs.git
cd Quora_Question_Pairs
```

### 🏗️ **2. Create Conda Environment**
```bash
conda create -n quora_app python=3.10
conda activate quora_app
```

### 📦 **3. Install Dependencies**
```bash
pip install tensorflow==2.13.0 flask==2.3.3 nltk==3.8.1 numpy==1.24.3 scikit-learn==1.3.0
```

### 📚 **4. Download NLTK Data**
```python
import nltk
nltk.download('stopwords')
```

---

## 📁 Project Structure

```
Quora_Question_Pairs/
├── app.py                      # Main Flask application
├── best_quora_model.h5         # Best trained model weights
├── final_quora_model.h5        # Final trained model
├── tokenizer/
│   └── tokenizer.pkl           # Trained tokenizer
├── templates/
│   └── index.html              # Web interface
├── static/
│   └── style.css               # Styling
├── Quora_Question_Pairs.ipynb  # Jupyter Notebook for model development
└── README.md                   # This file
```

---

## 🚦 Quick Start

1. **Activate Environment**  
    ```bash
    conda activate quora_app
    ```
2. **Start the Server**  
    ```bash
    python app.py
    ```
3. **Access the Application**  
    - 🌍 Web Interface: [http://localhost:5000](http://localhost:5000)
    - 🔗 API Base URL: [http://localhost:5000](http://localhost:5000)

---

## 🔌 API Endpoints

### 🟢 **Single Prediction**
```http
POST /predict
Content-Type: application/json

{
    "question1": "What is machine learning?",
    "question2": "What is ML?"
}
```

### 🟣 **Batch Prediction**
```http
POST /batch_predict
Content-Type: application/json

{
    "pairs": [
        {
            "question1": "How to learn Python?",
            "question2": "Best way to learn Python programming?"
        },
        {
            "question1": "What is AI?",
            "question2": "How to cook pasta?"
        }
    ]
}
```

### 🟡 **Model Status**
```http
GET /model_status
```

### 🔵 **Health Check**
```http
GET /health
```

---

## 📝 Usage Examples

### 🐍 **Python Client**
```python
import requests
import json

url = "http://localhost:5000/predict"
data = {
    "question1": "What is machine learning?",
    "question2": "What is ML?"
}

response = requests.post(url, json=data)
print(json.dumps(response.json(), indent=2))
```

### 💻 **cURL Example**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "question1": "How to learn Python?",
    "question2": "Best way to learn Python programming?"
  }'
```

---

## 🧠 Model Architecture

The system uses a **Siamese LSTM** architecture:

```
Input Questions → Embedding Layer → Bidirectional LSTM → 
Layer Normalization → Feature Concatenation → 
Dense Layers (256-128-64) → Output (Sigmoid)
```

**Key Components:**
- 🏗️ **Shared Embedding:** 300-dimensional embeddings
- 🔄 **Bidirectional LSTM:** 128 units with dropout
- 🧩 **Similarity Features:** Combined representations
- 🏁 **Classification Head:** Multiple dense layers with batch normalization

---

## ⚙️ Configuration

### 🛡️ **Environment Variables**
```bash
export FLASK_ENV=production
export MAX_LENGTH=128
export MODEL_PATH=best_quora_model.h5
```

### 🧾 **Model Parameters**
- Max Sequence Length: `128`
- Embedding Dimension: `300`
- Batch Size: `32`
- Learning Rate: `0.001`
- Vocabulary Size: `92,204`

---

## 🛠️ Customization

### ➕ **Adding New Training Data**
- Prepare your dataset with `question1`, `question2`, and `is_duplicate` columns
- Run the preprocessing pipeline
- Retrain the model with the updated dataset

### 🏗️ **Modifying Model Architecture**
- Edit the `create_siamese_lstm_model()` function in `app.py` to adjust:
    - LSTM units
    - Dense layer sizes
    - Dropout rates
    - Activation functions

---

## 📊 Performance Monitoring

The application includes:
- 🩺 Health endpoints for monitoring
- 📈 Model status information
- 📝 Prediction logging
- 🚨 Error tracking

---

## 🐛 Troubleshooting

### ⚠️ **Common Issues**

- ❌ **Model Loading Failed**
    - Check if model files exist in correct location
    - Verify TensorFlow version compatibility

- ❓ **Tokenizer Errors**
    - Ensure `tokenizer.pkl` is in `tokenizer/` directory
    - Check file permissions

- 🧠 **Memory Issues**
    - Reduce batch size for predictions
    - Use smaller sequence length

### 📋 **Logs Location**
- Application logs are printed to console
- Prediction results are logged in real-time

---

## 🤝 Contributing

1. 🍴 Fork the repository
2. 🌿 Create a feature branch (`git checkout -b feature/amazing-feature`)
3. 💾 Commit your changes (`git commit -m 'Add amazing feature'`)
4. 🚀 Push to the branch (`git push origin feature/amazing-feature`)
5. 📬 Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- 🙏 Quora for the question pairs dataset
- 🧑‍💻 TensorFlow and Keras teams
- 🌐 Flask framework contributors
- 📚 NLTK for text processing utilities

---

## 📞 Support

- 🐞 Create an issue in the repository
- 📖 Check the troubleshooting section
- 📚 Review the API documentation

---

<p align="center">
  Built with ❤️ using Python, TensorFlow, and Flask
</p>

<p align="center">
  <a href="https://github.com/Ramrajkrushn25/Quora_Question_Pairs">🌟 GitHub: Ramrajkrushn25/Quora_Question_Pairs 🌟</a>
</p>