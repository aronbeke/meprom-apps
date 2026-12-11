'''
Rejection prediction model: multicomponent message-passing neural network (MPNN) trained on NF10K.

    rejection_model.features   feature columns and processing of prediction inputs
    rejection_model.splits     test / cross-validation split and loss weights
    rejection_model.mpnn       dataset, model and trainer / predictor (built on the bundled chemprop package)

Entry points: rejection_model_train.py (training) and rejection_model_predict.py (prediction).
'''
