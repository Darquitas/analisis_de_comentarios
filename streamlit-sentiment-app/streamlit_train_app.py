import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib # Para guardar y cargar el modelo

def train_and_save_model():
    """Entrena un modelo RandomForestClassifier con el dataset Iris y lo guarda."""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target

    # Dividir los datos (aunque para un demo simple no es estrictamente necesario, es buena práctica)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entrenar el modelo
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Guardar el modelo entrenado
    joblib.dump(model, 'iris_model.pkl')
    print("Modelo entrenado y guardado como 'iris_model.pkl'")

    # También guardamos las columnas de características para referencia en Streamlit
    joblib.dump(X.columns.tolist(), 'iris_feature_names.pkl')
    print("Nombres de las características guardados como 'iris_feature_names.pkl'")

if __name__ == "__main__":
    train_and_save_model()