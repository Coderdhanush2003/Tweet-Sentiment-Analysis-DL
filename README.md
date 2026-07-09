# Tweet-Sentiment-Analysis-DL

A Deep Learning project built with TensorFlow and Keras designed to classify the sentiment of social media posts. The model leverages natural language preprocessing, tokenization, word embeddings, and global average pooling to categorize tweets into **Positive**, **Negative**, or **Neutral** classes.

## 📊 Dataset Overview

The project utilizes the [Twitter Entity Sentiment Analysis dataset](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis?select=twitter_validation.csv) from Kaggle. The dataset contains labeled tweets assessing sentiments toward various entities (such as brands, games, and products):

* **Training Matrix:** 61,121 post-cleanup samples used to train and optimize network weights.
* **Validation Matrix:** 828 completely unseen validation samples used for final evaluation.
* **Target Classes:** 3 distinct categories mapped numerically:
* `2` ➡️ **Positive**
* `1` ➡️ **Neutral**
* `0` ➡️ **Negative**


* **Data Refinement:** All rows labeled "Irrelevant" and null values were stripped during the cleaning pipeline.

---

## 🛠️ Workflow & Code Structure

* **Data Cleaning & Filtering:** Handling missing text records and removing the `"Irrelevant"` sentiment class to construct a clean, three-class categorical objective.
* **Text Tokenization:** Standardizing raw text data using Keras's `Tokenizer` with a limit of `10,000` unique words and a fallback `<OOV>` (Out-of-Vocabulary) token for unseen test words.
* **Sequence Padding:** Converting tokenized text into numeric arrays and padding/truncating them to a uniform sequence length of `50` (`maxlen=50`) to ensure consistent input matrix sizing.
* **Model Architecture:** Configuring a Sequential Neural Network utilizing a semantic `Embedding` layer (mapping 10,000 words to a dense 64-dimensional space) followed by a `GlobalAveragePooling1D` layer to compress temporal sequences without heavy recurrent overhead.
* **Compilation & Training:** Building the network with the Adam optimizer and tracking metrics via Sparse Categorical Crossentropy loss across a 10-epoch training run.
* **Production Inference Script:** Integrating an end-to-end inference pipeline that transforms custom string inputs into padded numeric sequences, passes them to the model, and decodes the softmax probabilities using `np.argmax()` to output a clear human-readable sentiment.

---

## 📈 Performance Summary

| Split Layer | Epoch / Evaluation | Loss Metric | Accuracy Metric |
| --- | --- | --- | --- |
| **Training Set** | Epoch 1 | 0.7666 | 65.90% |
| **Training Set** | Epoch 5 | 0.3394 | 86.49% |
| **Training Set** | Epoch 10 | 0.2377 | 90.38% |
| **Validation Set** | Final Evaluation (Unseen) | 0.1748 | 94.93% |

> **Key Takeaway:** The model successfully converged over 10 epochs, steadily dropping training loss to 0.2377. The lightweight embedding architecture generalizes exceptionally well, achieving an outstanding **94.93% accuracy** on the validation set.

---

## 🧩 Model Layer Topology

```
Model: "Sequential"
=================================================================
Layer (type)                Output Shape              Param #   
=================================================================
Embedding                   (None, 50, 64)            640,000   
GlobalAveragePooling1D      (None, 64)                0         
Dense (ReLU)                (None, 64)                4,160     
Dense (Softmax)             (None, 3)                 195       
=================================================================
Total Trainable Parameters: 644,355 (2.46 MB)

```

---

## 🚀 Technologies Used

* **Python 3**
* **TensorFlow / Keras:** `Sequential` model architecture, `Embedding` layers, word vector pooling, and categorical compilations.
* **NumPy:** High-speed array restructuring, prediction mapping, and matrix manipulation.
* **Pandas:** CSV data parsing, missing value cleanup (`.dropna()`), filtering, and label mapping.
* **Google Colab:** Interactive notebook execution and hardware acceleration.
