import tensorflow_hub as hub
import tensorflow as tf
from sklearn.metrics.pairwise import cosine_similarity
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns


def create_google_model(model_path):
    #source: https://www.kaggle.com/models/google/universal-sentence-encoder
    model_path = model_path

    # Load the Universal Sentence Encoder model from the local directory
    embed = hub.load(model_path)
    # Access the default signature
    embed_function = embed.signatures['default']
    return embed_function

def create_similarity_from_model(col_1, col_2):
    embeddings_col_1 = google_model(tf.constant(col_1.tolist()))['default'].numpy()
    embeddings_col_2 = google_model(tf.constant(col_2.tolist()))['default'].numpy()

    # Compute cosine similarity between the embeddings
    similarities_matrix = cosine_similarity(embeddings_col_1, embeddings_col_2)
    return similarities_matrix

def plot_heatmap(similarities_matrix, y_column, x_column, y_column_name, x_column_name):
    # Create DataFrame for the heatmap
    heatmap_df = pd.DataFrame(similarities_matrix, index=y_column, columns=x_column)
    # Create a black-to-white colormap
    cmap = LinearSegmentedColormap.from_list("black_white", ["white", "black"])
    # Plotting
    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_df, annot=True, cmap=cmap, fmt='.8f', cbar=True, 
                xticklabels=x_column, yticklabels=y_column)
    plt.title('Similarity Heatmap')
    plt.xlabel(x_column_name)
    plt.ylabel(y_column_name)
    plt.show()

def find_most_similar_value_from_another_table(similarity_matrix, df1, df2, description_col_name_1, description_col_name_2):
    # Find most similar values and their similarity scores
    results = []
    for i, sim_row in enumerate(similarity_matrix):
        max_sim_idx = np.argmax(sim_row)
        max_sim_value = sim_row[max_sim_idx]
        most_similar_value = df2[description_col_name_2].iloc[max_sim_idx]
        results.append({
            description_col_name_1: df1[description_col_name_1].iloc[i],
            'Most_Similar from' + ' ' + description_col_name_2 : most_similar_value,
            'Max_Similarity': max_sim_value
        })  
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    return results_df



#and the code is:

#laod google model
google_model = create_google_model(model_path)


# Example data for each DataFrame
data1 = {
    'Description 1': [
        'Red rose bouquet',
        'White lily arrangement',
        'Yellow tulip vase'
    ]
}

data2 = {
    'Description 2': [
        'Orchid centerpiece',
        'Sunflower bunch',
        'Mixed flower basket'
    ]
}

# Create the DataFrames
df1 = pd.DataFrame(data1)
df2 = pd.DataFrame(data2)

similarities_matrix = create_similarity_from_model(df1['Description 1'], df2['Description 2'])
most_similar_df = find_most_similar_value_from_another_table(similarities_matrix, df1, df2, 'Description 1', 'Description 2')
print(most_similar_df)
plot_heatmap(similarities_matrix, df1['Description 1'], df2['Description 2'], 'Description 1', 'Description 2')