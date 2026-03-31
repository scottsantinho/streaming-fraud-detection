FROM apache/spark:4.0.0-python3

# Install Python ML dependencies needed for model deserialization.
# LightGBM is required because joblib.load() needs the LGBMClassifier class
# to reconstruct the serialized model object.
USER root
RUN pip install --no-cache-dir \
    joblib==1.5.3 \
    lightgbm==4.6.0 \
    prometheus_client==0.24.1 \
    pandas==2.2.3 \
    numpy==2.2.6 \
    scikit-learn==1.6.1 \
    scipy==1.15.3 \
    pyarrow==19.0.1
RUN mkdir -p /opt/spark/checkpoints && chown spark:spark /opt/spark/checkpoints
USER spark
