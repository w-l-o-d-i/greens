import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import io

# --- Konfiguracja ---
MODEL_PATH = "mobile_fruit_classifier.tflite"
DATA_PATH = "fruits_vegetables_weights_full.csv"
IMAGE_SIZE = (100, 100) 

# POPRAWKA: Stała lista etykiet w kolejności zgodnej z treningiem modelu (podana przez użytkownika)
CORRECT_LABEL_ORDER = [
    "Banana", "Onion White", "Cantaloupe 1", "Peach Flat", "Corn", "Apricot", 
    "Chestnut", "Cherry Wax Red", "Nut Forest", "Apple Red 2", "Mango Red", 
    "Melon Piel de Sapo", "Avocado ripe", "Apple Red 1", "Cantaloupe 2", 
    "Onion Red Peeled", "Tomato 3", "Salak", "Passion Fruit", "Onion Red", 
    "Cherry Wax Black", "Apple Red Delicious", "Kaki", "Pepper Orange", "Pear Red",
    "Lemon", "Kohlrabi", "Cherry Wax Yellow", "Cucumber Ripe", "Cauliflower", 
    "Potato White", "Walnut", "Banana Lady Finger", "Pepper Red", "Tomato Cherry Red",
    "Eggplant", "Plum 3", "Pepper Yellow", "Tomato Yellow", "Potato Red", 
    "Pear Williams", "Cherry Rainier", "Cherry 2", "Mulberry", "Pear", "Cherry 1",
    "Pepper Green", "Peach 2", "Grape White", "Redcurrant", "Strawberry", 
    "Hazelnut", "Raspberry", "Apple Red Yellow 1", "Cocos", "Strawberry Wedge", 
    "Pear Kaiser", "Mandarine", "Lemon Meyer", "Pomegranate", "Watermelon", 
    "Cactus fruit", "Pineapple Mini", "Papaya", "Nectarine", "Apple Red Yellow 2", 
    "Apple Red 3", "Ginger Root", "Potato Sweet", "Huckleberry", "Kumquats", 
    "Pear Abate", "Grape White 4", "Tamarillo", "Quince", "Nectarine Flat", 
    "Pear Forelle", "Beetroot", "Clementine", "Grapefruit White", "Tomato 4", 
    "Cucumber Ripe 2", "Guava", "Grape White 2", "Corn Husk", "Apple Golden 1", 
    "Tomato Maroon", "Limes", "Lychee", "Peach", "Apple Pink Lady", "Grape White 3",
    "Tangelo", "Dates", "Mango", "Mangostan", "Plum", "Kiwi", "Apple Braeburn", 
    "Grape Pink", "Potato Red Washed", "Rambutan", "Fig", "Pitahaya Red", 
    "Apple Golden 3", "Physalis with Husk", "Pomelo Sweetie", "Grapefruit Pink", 
    "Granadilla", "Tomato not Ripened", "Pineapple", "Apple Granny Smith", 
    "Apple Crimson Snow", "Physalis", "Maracuja", "Nut Pecan", "Avocado", 
    "Pear 2", "Pear Monster", "Tomato 2", "Orange", "Pepino", "Blueberry", 
    "Banana Red", "Apple Golden 2", "Tomato 1", "Pear Stone", "Grape Blue", 
    "Tomato Heart", "Plum 2", "Carambula"
]


# --- Funkcje pomocnicze (cache'owane dla wydajności) ---

@st.cache_resource
def load_model(model_path):
    """Ładuje model TFLite i alokuje tensory."""
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        st.success("Model TFLite załadowany pomyślnie!")
        return interpreter
    except ValueError as e:
        st.error(f"Błąd podczas ładowania modelu: {e}")
        st.error(f"Upewnij się, że plik '{model_path}' znajduje się w tym samym katalogu co app.py.")
        return None
    except Exception as e:
        st.error(f"Wystąpił nieoczekiwany błąd: {e}")
        return None

@st.cache_data
# POPRAWKA: Funkcja przyjmuje teraz stałą listę etykiet
def load_data(data_path, correct_labels):
    """Ładuje dane o wagach z pliku CSV i używa przekazanej listy etykiet."""
    try:
        df = pd.read_csv(data_path, sep=';')
        
        # POPRAWKA: Używamy stałej, poprawnej listy etykiet, a nie kolejności z CSV
        labels = correct_labels
        
        # Konwertuj wszystkie kolumny wag na stringi, aby uniknąć problemów z typowaniem (np. '0,6')
        df['min'] = df['min'].astype(str)
        df['max'] = df['max'].astype(str)
        df['avg'] = df['avg'].astype(str)

        # Tworzy słownik do szybkiego wyszukiwania wag (to jest nadal potrzebne)
        weights_data = df.set_index('name').to_dict('index')
        
        st.success("Dane o wagach załadowane pomyślnie!")

        # Sprawdzenie, czy wszystkie etykiety modelu znajdują się w pliku CSV z wagami
        missing_weights = [label for label in labels if label not in weights_data]
        if missing_weights:
            st.warning(f"Brak danych o wadze dla {len(missing_weights)} etykiet (np.: {', '.join(missing_weights[:5])}...). Będą one poprawnie rozpoznawane, ale nie pokażą wagi.")

        return labels, weights_data
    except FileNotFoundError:
        st.error(f"Błąd: Nie znaleziono pliku CSV: '{data_path}'")
        st.error("Upewnij się, że plik z danymi znajduje się w tym samym katalogu co app.py.")
        return [], {}
    except Exception as e:
        st.error(f"Błąd podczas ładowania pliku CSV: {e}")
        return [], {}

def preprocess_image(image):
    """Przetwarza obrazek z PIL do formatu akceptowanego przez model."""
    # Konwersja do RGB (na wypadek obrazów PNG z kanałem alfa)
    img = image.convert('RGB')
    # Zmiana rozmiaru
    img = img.resize(IMAGE_SIZE)
    # Konwersja do tablicy numpy
    img_array = np.array(img)
    # Skalowanie do zakresu [0, 1]
    img_array = img_array / 255.0
    # Dodanie wymiaru wsadowego (batch dimension) i konwersja na float32
    img_batch = np.expand_dims(img_array, axis=0).astype(np.float32)
    return img_batch

def run_inference(interpreter, img_batch):
    """Uruchamia inferencję na załadowanym modelu."""
    # Pobranie szczegółów wejścia i wyjścia
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Ustawienie tensora wejściowego
    interpreter.set_tensor(input_details[0]['index'], img_batch)
    
    # Uruchomienie inferencji
    interpreter.invoke()
    
    # Pobranie wyników
    prediction = interpreter.get_tensor(output_details[0]['index'])
    return prediction

# --- Główna aplikacja Streamlit ---

st.set_page_config(page_title="Innowacyjna Waga AI", layout="centered")
st.title("🍓 Innowacyjna Waga Owoców i Warzyw 🥦")

# Ładowanie modelu i danych
interpreter = load_model(MODEL_PATH)
# POPRAWKA: Przekazujemy naszą stałą listę etykiet do funkcji ładującej
labels, weights_data = load_data(DATA_PATH, CORRECT_LABEL_ORDER)

if interpreter is None or not labels:
    st.warning("Aplikacja nie może działać poprawnie bez załadowanego modelu i danych.")
else:
    st.write("Zrób zdjęcie lub prześlij obraz owocu/warzywa, aby je zidentyfikować i poznać jego przybliżoną wagę.")

    # POPRAWKA: Dodanie zakładek do wyboru źródła obrazu (przesyłanie lub aparat)
    tab1, tab2 = st.tabs(["Prześlij zdjęcie", "Zrób zdjęcie"])

    with tab1:
        uploaded_file = st.file_uploader("Wybierz zdjęcie...", type=["jpg", "jpeg", "png"], key="uploader")
    
    with tab2:
        camera_file = st.camera_input("Użyj aparatu", key="camera")

    # Ustalenie, który plik będzie przetwarzany
    file_to_process = None
    caption = ""
    if uploaded_file is not None:
        file_to_process = uploaded_file
        caption = "Przesłane zdjęcie"
    elif camera_file is not None:
        file_to_process = camera_file
        caption = "Zdjęcie z aparatu"
    
    # Kontynuuj tylko, jeśli mamy obraz z któregokolwiek źródła
    if file_to_process is not None:
        try:
            # Otworzenie obrazka
            image = Image.open(file_to_process)
            
            # Wyświetlenie przesłanego obrazka
            st.image(image, caption=caption, use_container_width=True)
            
            st.write("Przetwarzanie...")
            
            # Krok 1: Przetwarzanie obrazu (dostosowanie do modelu)
            img_batch = preprocess_image(image)
            
            # Krok 2: Uruchomienie inferencji
            prediction = run_inference(interpreter, img_batch)
            
            # Krok 3: Post-processing wyników
            predicted_class_index = np.argmax(prediction)
            
            # Sprawdzenie, czy indeks jest w zakresie naszej listy etykiet
            if 0 <= predicted_class_index < len(labels):
                predicted_label = labels[predicted_class_index]
                confidence = np.max(prediction) * 100
                
                st.success(f"Wykryto obiekt z {confidence:.2f}% pewnością.")
                
                # Krok 4: Wyświetlanie wyników
                st.header(f"1x {predicted_label}")
                
                # Krok 5: Wyszukiwanie i wyświetlanie wag
                item_weights = weights_data.get(predicted_label)
                
                if item_weights:
                    col1, col2, col3 = st.columns(3)
                    # Wyświetlamy dane jako string, obsługując przecinki dziesiętne (np. '0,6')
                    col1.metric("Min. waga", f"{item_weights['min']} g")
                    col2.metric("Śr. waga", f"{item_weights['avg']} g")
                    col3.metric("Max. waga", f"{item_weights['max']} g")
                else:
                    st.error(f"Niestety, nie znaleziono danych o wadze dla: {predicted_label}")
            else:
                st.error(f"Błąd krytyczny: Model zwrócił indeks ({predicted_class_index}), który jest poza zakresem listy etykiet ({len(labels)}).")

        except Exception as e:
            st.error(f"Wystąpił błąd podczas przetwarzania obrazu: {e}")

