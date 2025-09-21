import os
from flask import Flask, request, jsonify
from flask_cors import CORS # Import the CORS library
from PIL import Image
import numpy as np
import tensorflow as tf

# --- Basic Flask App Setup ---
app = Flask(__name__)
CORS(app) # This line enables CORS for your entire app

# --- Load The Pre-trained Model ---
# This line loads the food recognition model you trained.
# Make sure the path 'model_trained_101class.hdf5' is correct.
try:
    # UPDATED: Changed the model filename to the 101-class version
    model = tf.keras.models.load_model('model_trained_101class.hdf5')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- Define Food Classes & Nutritional Database ---
# The model predicts a number (an index). We need to map this index back to a food name.
# UPDATED: This list now contains all 101 food classes the model was trained on.
class_names = [
    'apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare',
    'beet_salad', 'beignets', 'bibimbap', 'bread_pudding', 'breakfast_burrito',
    'bruschetta', 'caesar_salad', 'cannoli', 'caprese_salad', 'carrot_cake',
    'ceviche', 'cheesecake', 'cheese_plate', 'chicken_curry', 'chicken_quesadilla',
    'chicken_wings', 'chocolate_cake', 'chocolate_mousse', 'churros', 'clam_chowder',
    'club_sandwich', 'crab_cakes', 'creme_brulee', 'croque_madame', 'cup_cakes',
    'deviled_eggs', 'donuts', 'dumplings', 'edamame', 'eggs_benedict', 'escargots',
    'falafel', 'filet_mignon', 'fish_and_chips', 'foie_gras', 'french_fries',
    'french_onion_soup', 'french_toast', 'fried_calamari', 'fried_rice', 'frozen_yogurt',
    'garlic_bread', 'gnocchi', 'greek_salad', 'grilled_cheese_sandwich', 'grilled_salmon',
    'gyoza', 'hamburger', 'hot_and_sour_soup', 'hot_dog', 'huevos_rancheros', 'hummus',
    'ice_cream', 'lasagna', 'lobster_bisque', 'lobster_roll_sandwich',
    'macaroni_and_cheese', 'macarons', 'macaroons', 'miso_soup', 'mussels',
    'nachos', 'omelette', 'onion_rings', 'oysters', 'pad_thai', 'paella', 'pancakes',
    'panna_cotta', 'peking_duck', 'pho', 'pizza', 'pork_chop', 'poutine', 'prime_rib',
    'pulled_pork_sandwich', 'ramen', 'ravioli', 'red_velvet_cake', 'risotto', 'samosa',
    'sashimi', 'scallops', 'seaweed_salad', 'shrimp_and_grits', 'spaghetti_bolognese',
    'spaghetti_carbonara', 'spring_rolls', 'steak', 'strawberry_shortcake', 'sushi',
    'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles'
]

# In a real-world application, this would be a proper database.
# For this example, we'll use a simple Python dictionary.
# NOTE: This database is just a sample and needs to be populated for all 101 classes.
nutritional_database = {
    'apple_pie': {'calories': 237, 'protein': 2, 'carbs': 34, 'fats': 11},
    'cheesecake': {'calories': 321, 'protein': 6, 'carbs': 26, 'fats': 22},
    'chicken_curry': {'calories': 240, 'protein': 22, 'carbs': 8, 'fats': 14},
    'french_fries': {'calories': 312, 'protein': 3.4, 'carbs': 41, 'fats': 15},
    'ice_cream': {'calories': 207, 'protein': 3.5, 'carbs': 24, 'fats': 11},
    'pizza': {'calories': 266, 'protein': 11, 'carbs': 33, 'fats': 10},
    'ramen': {'calories': 436, 'protein': 15, 'carbs': 62, 'fats': 14},
    'samosa': {'calories': 262, 'protein': 4, 'carbs': 24, 'fats': 17},
    'steak': {'calories': 271, 'protein': 25, 'carbs': 0, 'fats': 19},
    'sushi': {'calories': 143, 'protein': 5, 'carbs': 27, 'fats': 1},
    'seaweed_salad': {'calories': 60, 'protein': 5, 'carbs': 10, 'fats': 1},
    'waffles': {'calories': 291, 'protein': 8, 'carbs': 33, 'fats': 14},
    'hamburger': {'calories': 295, 'protein': 17, 'carbs': 24, 'fats': 15}
}

# --- Image Preprocessing Function ---
def preprocess_image(image_file):
    """
    Takes an image file, resizes it to 224x224, converts it to a NumPy array,
    and prepares it for the model.
    """
    img = Image.open(image_file.stream).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0) # Create a batch
    img_array = img_array / 255.0 # Normalize
    return img_array

# --- API Endpoint Definition ---
@app.route('/recognize-food', methods=['POST'])
def recognize_food():
    """
    This is the main API endpoint. It receives an image, uses the model to
    predict the food, and returns the nutritional information.
    """
    if model is None:
        return jsonify({'error': 'Model is not loaded!'}), 500

    # 1. Check if an image file was uploaded
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400

    if file:
        try:
            # 2. Preprocess the image for the model
            processed_image = preprocess_image(file)

            # 3. Get the model's prediction
            prediction = model.predict(processed_image)
            predicted_index = np.argmax(prediction)
            predicted_class_name = class_names[predicted_index]

            # 4. Look up nutritional data
            nutritional_info = nutritional_database.get(predicted_class_name, {})

            # 5. Create the response
            response_data = {
                'food_name': predicted_class_name.replace('_', ' ').title(),
                'calories': nutritional_info.get('calories', 'N/A'),
                'protein': nutritional_info.get('protein', 'N/A'),
                'carbs': nutritional_info.get('carbs', 'N/A'),
                'fats': nutritional_info.get('fats', 'N/A')
            }
            return jsonify(response_data)

        except Exception as e:
            print(f"Error during prediction: {e}")
            return jsonify({'error': 'Error processing the image.'}), 500

    return jsonify({'error': 'An unknown error occurred'}), 500

# --- Run the Flask App ---
if __name__ == '__main__':
    # Use 0.0.0.0 to make it accessible on your network
    app.run(host='0.0.0.0', port=5000, debug=True)