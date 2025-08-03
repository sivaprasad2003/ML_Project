import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load the dataset from the CSV file.
# Ensure 'jobs_dataset.csv' is in the same directory as this script.
try:
    df = pd.read_csv('jobs_dataset.csv')
except FileNotFoundError:
    print("Error: 'jobs_dataset.csv' not found.")
    print("Please make sure the dataset file is in the correct directory.")
    # Create a dummy dataframe to prevent further errors
    df = pd.DataFrame({
        'job_title': ['Software Engineer'],
        'description': ['Develops software'],
        'category': ['IT'],
        'required_skills': ['Python'],
        'expected_salary': [100000]
    })


print("--- Dataset Head ---")
print(df.head())
print("\n--- Dataset Info ---")
df.info()
print("\n")


print("==========================")
print("Job Posting Classification")
print("==========================\n")

# --- 1.1: Data Preprocessing and Feature Extraction ---
# For classification, we'll use the 'description' as our feature (X)
# and 'category' as our target (y).

# Define features (X) and target (y)
X = df['description']
y = df['category']

# Create a TF-IDF Vectorizer to convert text descriptions into a matrix of TF-IDF features.
# TF-IDF (Term Frequency-Inverse Document Frequency) reflects how important a word is to a document in a collection.
tfidf_vectorizer_classify = TfidfVectorizer(stop_words='english', max_df=0.95, min_df=2)

# Transform the text data into numerical vectors
X_tfidf = tfidf_vectorizer_classify.fit_transform(X)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples\n")

# We'll use a Linear Support Vector Machine (SVM), which is highly effective for text classification.
print("--- Training the Classification Model (Linear SVM) ---")
classifier = LinearSVC(random_state=42)
classifier.fit(X_train, y_train)
print("Model training complete.\n")

# Evaluate the model's performance on the test set.
print("--- Evaluating the Classification Model ---")
y_pred = classifier.predict(X_test)

# Print the classification report which includes Precision, Recall, and F1-Score.
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Let's test the trained classifier with a new, unseen job description.
print("--- Example: Classifying a New Job Description ---")
new_job_description = "We are looking for a data scientist to build machine learning models and analyze data."
new_job_vector = tfidf_vectorizer_classify.transform([new_job_description])
predicted_category = classifier.predict(new_job_vector)
print(f"New Job Description: '{new_job_description}'")
print(f"Predicted Category: {predicted_category[0]}\n")

print("=======================================")
print("Content-Based Job Recommendation System")
print("=======================================\n")

# --- 2.1: Data Preprocessing and Feature Extraction ---
# We will create a combined feature set from 'description' and 'required_skills' for better matching.
# We fill any missing values in 'required_skills' with an empty string.
df['required_skills'] = df['required_skills'].fillna('')
df['combined_features'] = df['description'] + ' ' + df['required_skills']

# Create a new TF-IDF Vectorizer for the recommendation task
tfidf_vectorizer_recommend = TfidfVectorizer(stop_words='english')
job_feature_matrix = tfidf_vectorizer_recommend.fit_transform(df['combined_features'])

# Calculate the cosine similarity between all jobs based on their features.
# This creates a matrix where each job is compared to every other job.
cosine_sim_matrix = cosine_similarity(job_feature_matrix, job_feature_matrix)

# This function takes a user's skills and finds the most similar jobs.
def recommend_jobs(user_skills, top_n=5):
    """
    Recommends jobs based on user skills using cosine similarity.

    Args:
        user_skills (str): A string of user skills (e.g., "Python, SQL, Machine Learning").
        top_n (int): The number of top recommendations to return.

    Returns:
        pandas.DataFrame: A DataFrame of the top N recommended jobs.
    """
    print(f"\n--- Generating recommendations for user with skills: '{user_skills}' ---")
    # 1. Transform the user's skills into a TF-IDF vector
    user_vector = tfidf_vectorizer_recommend.transform([user_skills])

    # 2. Calculate the cosine similarity between the user's skills and all jobs
    sim_scores = cosine_similarity(user_vector, job_feature_matrix).flatten()

    # 3. Get the indices of the top N most similar jobs
    # We use argsort to get the indices that would sort the array, then take the top N.
    top_job_indices = np.argsort(sim_scores)[-top_n:][::-1]

    # 4. Get the similarity scores for the top jobs
    top_job_scores = sim_scores[top_job_indices]

    # 5. Retrieve the top N recommended jobs from the original DataFrame
    recommended_jobs = df.iloc[top_job_indices].copy()
    recommended_jobs['matching_score'] = top_job_scores

    return recommended_jobs[['job_title', 'category', 'description', 'required_skills', 'matching_score']]


# Get user profile as input from the command line.
print("--- Enter Your Skills to Get Job Recommendations ---")
user_profile_skills = input("Please enter your skills (comma-separated, e.g., Python, Machine Learning, SQL): ")

# Get recommendations based on user input
if user_profile_skills:
    recommendations = recommend_jobs(user_profile_skills)
    print("Top 5 Job Recommendations based on your skills:")
    print(recommendations)
else:
    print("\nNo skills entered. Cannot provide recommendations.")
