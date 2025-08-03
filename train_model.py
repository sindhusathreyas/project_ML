import os
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model

# Paths
image_folder = r'C:\Users\Sindhu S\Desktop\poverty - Copy - Copy\timages'  # Adjust to your training folder
image_paths = [os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

# Model setup
base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
model = Model(inputs=base_model.input, outputs=base_model.output)

# Extract features
features = []
for img_path in image_paths:
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    feature = model.predict(img_array)
    features.append(feature.flatten())

# Convert to float64 array
features = np.array(features, dtype=np.float64)
np.save('features.npy', features)
print("✅ Features extracted and saved as float64.")
from sklearn.preprocessing import StandardScaler
import pickle

scaler = StandardScaler()
scaler.fit(features)

with open(r'C:\Users\Sindhu S\Desktop\poverty - Copy - Copy\scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ Scaler saved with float64 compatibility.")
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Elbow method
inertia = []
k_range = range(1, 10)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(features)
    inertia.append(km.inertia_)

plt.plot(k_range, inertia, 'bo-')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.savefig('elbow_plot.png')
plt.show()
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(features)

with open(r'C:\Users\Sindhu S\Desktop\poverty - Copy - Copy\kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

print("✅ KMeans model saved.")




