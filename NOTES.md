# Installation
conda create -n mlops python=3 pip
conda activate mlops

pip install -r ./requirements.txt

# Data Images
unzip images.zip to /data

# Extras

## better than: pip freeze
pip install pigar
pigar generate

mv ~/Downloads/Rakuten.ipynb ./colab/GoogleColab.ipynb
############################################################

jupyter notebook password

jupyter notebook  --ip 192.168.178.97 --port 8888
pass: sameer

############################################################
pip install backgroundremover

mkdir ./data/images_bgrm
mkdir ./data/images_bgrm/image_test
mkdir ./data/images_bgrm/image_train
backgroundremover -if "./data/images/image_test" -of "./data/images_bgrm/image_test"
backgroundremover -if "./data/images/image_train" -of "./data/images_bgrm/image_train"

bash ext/bg_removed.sh
############################################################
Find reusable code

pylint --recursive=y .

Remove unused imports

flake8 .

autoflake --in-place --remove-all-unused-imports --remove-unused-variables --recursive .

############################################################

Macbook
ssh -i "~/Mirror/ppk/security/data_enginering_machine.pem" ubuntu@34.243.212.1

HP
ssh -i "~/Shared/Sync/Mirror/ppk/security/data_enginering_machine.pem" ubuntu@34.243.212.1

find . -type f -name "._*"
find . -type f -name "._*" -delete


text_exploration
img_exploration

vectorization

text_modeling
img_modeling

main_modeling


pip install pylint
pylint --disable=all --enable=duplicate-code .






print("\n--- Further Steps for Comparison and Analysis ---")
print("1. **Per-Class Analysis**: Look at the classification reports for both models to understand class-specific performance.")
print("2. **Error Analysis**: Inspect misclassified samples to understand where each model struggles.")
print("3. **Hyperparameter Tuning**: Experiment with `max_features` for TF-IDF, `max_iter` for Logistic Regression, and dense layer sizes/learning rates for the multimodal model.")
print("4. **More Advanced Embeddings**: If resources allow and performance isn't sufficient, consider pre-trained Word2Vec or FastText embeddings with a simple Keras embedding layer instead of TF-IDF, before resorting back to large transformers.")
print("5. **Class Imbalance Handling**: Implement weighted loss functions or resampling techniques if classes are highly imbalanced.")


# --- Make predictions on X_test_raw using the better performing model ---
final_model_name = 'Multimodal' if multimodal_f1_macro > text_f1_macro else 'Text-only (Logistic Regression)'
print(f"\n--- Making Predictions on X_test_raw using the {final_model_name} Model ---")

if final_model_name == 'Multimodal':
    test_predictions_prob = multimodal_model.predict(
        {'text_input_multi_tfidf': test_tfidf_features.toarray(),
         'image_input_multi': test_image_features}
    )
    test_predictions_encoded = np.argmax(test_predictions_prob, axis=1)
else:
    test_predictions_encoded = lr_model.predict(test_tfidf_features)


test_predictions_prdtypecode = label_encoder.inverse_transform(test_predictions_encoded)

# Create a DataFrame for submission (or further analysis)
predictions_df = pd.DataFrame({
    'productid': X_test_raw['productid'],
    'prdtypecode': test_predictions_prdtypecode
})

print("\nSample predictions on X_test_raw:")
print(predictions_df.head())

# Save predictions to CSV (optional)
# predictions_df.to_csv('final_test_predictions.csv', index=False)
# print("\nPredictions saved to 'final_test_predictions.csv'")


streamlit run  src/streamlit/app.py 
streamlit run  src/streamlit/Rakuten_pr.py 


You can access the images used in the two videos above from DockerHub. Their names are "azizag/my_first_ml_image" for the first image and "azizag/my_second_ml_image" for the second image. We encourage you to pull these images to your computer and experiment with them as you wish. You can find the dataset used at this address: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv


python src/helpers/csv_to_parquet.py ./data/processed/X_train_multimodal.csv ./data/processed/X_train_multimodal.parquet
python src/helpers/csv_to_parquet.py ./data/processed/X_train_with_labels_ext.csv ./data/processed/X_train_with_labels_ext.parquet














# Check GPU force usage for tensorflow
import tensorflow as tf
from tensorflow.python.client import device_lib
print('****************************')
print(device_lib.list_local_devices())
print('****************************')
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

# List all physical devices (CPU and GPU)
physical_devices = tf.config.list_physical_devices()
print("Physical devices:", physical_devices)

# Get a list of available GPUs
gpus = tf.config.list_physical_devices('GPU')

if gpus:
    try:
        # Currently, memory growth needs to be the same across GPUs
        # This prevents TensorFlow from allocating all GPU memory at once.
        for gpu in gpus:
            tf.config.set_logical_device_configuration(gpu,
                                                       [tf.config.LogicalDeviceConfiguration(memory_limit=1024)]) # Example limit, adjust as needed
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        print("TensorFlow is configured to use GPU.")

    except RuntimeError as e:
        # Memory growth must be set before GPUs have been initialized
        print(e)
        print("Could not set memory growth. TensorFlow might have already initialized GPUs.")

else:
    print("No GPU devices found. TensorFlow will run on CPU.")
print('****************************')

