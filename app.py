import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.cluster import KMeans
import pickle
import matplotlib.pyplot as plt

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load ResNet50 model (excluding top layer)
model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

# Load the trained KMeans model
with open(r'C:\Users\Sindhu S\Desktop\poverty - Copy - Copy\kmeans_model.pkl', 'rb') as f:
    kmeans = pickle.load(f)

# Mapping cluster index to label
class_labels = {0: 'Poor', 1: 'Middle', 2: 'Rich'}

@app.route('/', methods=['GET', 'POST'])
def upload_predict():
    if request.method == 'POST':
        files = request.files.getlist("images")
        predictions = []

        for file in files:
            if file:
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(filepath)

                # Load and preprocess the image
                img = image.load_img(filepath, target_size=(224, 224))
                x = image.img_to_array(img)
                x = np.expand_dims(x, axis=0)
                x = preprocess_input(x)

                # Extract features
                # Extract features
                features = model.predict(x)
                # Convert to same dtype as KMeans model (to avoid dtype mismatch)
                expected_dtype = kmeans.cluster_centers_.dtype
                features = features.astype(expected_dtype)

                # Predict cluster
                cluster = kmeans.predict(features)[0]
                predictions.append(class_labels[cluster])


        # Count occurrences for bar chart
        poor = predictions.count('Poor')
        middle = predictions.count('Middle')
        rich = predictions.count('Rich')

        # Plot the distribution
        labels = ['Poor', 'Middle', 'Rich']
        values = [poor, middle, rich]

        plt.figure(figsize=(6, 4))
        plt.bar(labels, values, color=['red', 'orange', 'green'])
        plt.title("Poverty Prediction Class Distribution")
        plt.ylabel("Number of Images")
        plt.savefig(os.path.join('static', 'bar_chart.png'))
        plt.close()

        return render_template('result.html', bar_chart='static/bar_chart.png', predictions=predictions,total_images=len(predictions),
        count_poor=predictions.count('Poor'),
        count_middle=predictions.count('Middle'),
        count_rich=predictions.count('Rich')) 

    return render_template('index.html')
if __name__ == '__main__':
    app.run(debug=True)


