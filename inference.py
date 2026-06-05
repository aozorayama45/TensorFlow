import gc
import tensorflow as tf

# Configure GPU memory growth dynamically
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

def cleanup_gpu_memory():
    """
    Resets the global Keras state and forces garbage collection to free GPU memory.
    """
    tf.keras.backend.clear_session()
    gc.collect()

def run_inference(model_builder, inputs):
    """
    Runs inference using a model builder function and input data.
    Ensures all model references, intermediate tensors, and prediction outputs
    are explicitly dereferenced and cleaned up post-inference.
    """
    model = None
    predictions = None
    outputs = None
    try:
        model = model_builder()
        predictions = model(inputs)
        # Convert predictions to numpy to release the underlying TF tensor resources
        if hasattr(predictions, 'numpy'):
            outputs = predictions.numpy()
        else:
            outputs = predictions
        return outputs
    finally:
        # Explicitly dereference model and tensor variables
        del model
        del predictions
        cleanup_gpu_memory()
