from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

def train_final_model(X_train, y_train, X_val, y_val):
    print("Training the best model (SVM) with tuned parameters...")
    
    best_svm = SVC(
        C=0.1, 
        kernel='linear', 
        gamma='scale', 
        probability=True, 
        random_state=42
    )
    
    best_svm.fit(X_train, y_train)
    
    y_probs = best_svm.predict_proba(X_val)[:, 1]
    score = roc_auc_score(y_val, y_probs)
    
    return best_svm, score
