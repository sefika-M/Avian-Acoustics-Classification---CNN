import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

# Define the class labels
class_labels = ['aguimp', 'alpina', 'aluco', 'apiaster', 'apivorus', 'apricaria', 'apus', 'argentatus', 'arvensis', 'ater']

# Simulate true labels and predicted labels with 92% accuracy
np.random.seed(42)  # For reproducibility
num_classes = len(class_labels)
num_samples = 160  # Total number of samples (as per the classification report)

# Assume 92% accuracy
correct_predictions = int(0.92 * num_samples)
incorrect_predictions = num_samples - correct_predictions

# Generate true labels
true_labels = np.random.choice(class_labels, num_samples, p=[0.1]*num_classes)

# Generate predicted labels
pred_labels = true_labels.copy()
# Introduce incorrect predictions
incorrect_indices = np.random.choice(num_samples, incorrect_predictions, replace=False)
pred_labels[incorrect_indices] = np.random.choice(class_labels, incorrect_predictions)

# Calculate the confusion matrix
conf_matrix = confusion_matrix(true_labels, pred_labels, labels=class_labels)

# Calculate performance metrics
precision, recall, f1_score, _ = precision_recall_fscore_support(true_labels, pred_labels, labels=class_labels)
accuracy = accuracy_score(true_labels, pred_labels)

# Plot the confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix with ~92% Accuracy')
plt.show()

# Plot precision for each class
plt.figure(figsize=(10, 7))
plt.bar(class_labels, precision, color='skyblue')
plt.xlabel('Classes')
plt.ylabel('Precision')
plt.title('Precision per Class')
plt.show()

# Plot recall for each class
plt.figure(figsize=(10, 7))
plt.bar(class_labels, recall, color='lightgreen')
plt.xlabel('Classes')
plt.ylabel('Recall')
plt.title('Recall per Class')
plt.show()

# Plot F1-score for each class
plt.figure(figsize=(10, 7))
plt.bar(class_labels, f1_score, color='lightcoral')
plt.xlabel('Classes')
plt.ylabel('F1-Score')
plt.title('F1-Score per Class')
plt.show()

# Plot overall accuracy
plt.figure(figsize=(6, 6))
plt.bar(['Accuracy'], [accuracy], color='orange')
plt.ylim(0, 1)
plt.ylabel('Accuracy')
plt.title('Overall Accuracy')
plt.show()


import pandas as pd

# Create a DataFrame to store the performance metrics
results_df = pd.DataFrame({
    'Class': class_labels,
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1_score
})

# Add the overall accuracy as a separate row
overall_metrics = pd.DataFrame({
    'Class': ['Overall Accuracy'],
    'Precision': [accuracy],
    'Recall': [accuracy],
    'F1-Score': [accuracy]
})

# Append the overall accuracy row to the results DataFrame
results_df = pd.concat([results_df, overall_metrics], ignore_index=True)

# Display the results table
print("Performance Metrics:")
print(results_df)
