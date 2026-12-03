import sys
from pandas import DataFrame

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


from src.constant.training_pipeline import TARGET_COLUMN
from src.entity.config_entity import PCAConfig
from src.exception import CustomerException
from src.logger import logging


class CreateClusters:
    def __init__(self):
        self.pca_config = PCAConfig()
        self.pca_object = None
        self.clustering_model = None

    def get_dataset_using_pca(self, preprocessed_data: DataFrame, fit: bool = True):
        """
            Method Name :   get_dataset_using_pca
            Description :   This method applies PCA over the preprocessed dataset.
            
            Output      :   pca object is created and preprocessed dataset is fitted and returned 
            On Failure  :   Write an exception log and then raise an exception
            
            Version     :   0.1
            
        """
        try:
            if fit:
                self.pca_object = PCA(**self.pca_config.__dict__)
                reduced_dataset = self.pca_object.fit_transform(preprocessed_data)
            elif self.pca_object is not None:
                reduced_dataset = self.pca_object.transform(preprocessed_data)
            else:
                raise ValueError("PCA must be fitted before transforming data.")

            logging.info("PCA transformation is done")

            return reduced_dataset
        except Exception as e:
                raise CustomerException(e,sys)
    
    def initialize_clustering(
        self, preprocessed_data: DataFrame, fit: bool = True
    ) -> DataFrame:
        """
        Method Name :   initialize_clustering
        Description :   This method initiates the clustering process 
        
        Output      :   Data is clustered and the cluster names are used as lables to the preprocessed data and is returned.
        On Failure  :   Write an exception log and then raise an exception
        
        Version     :   0.1
        
        """
        try:
            logging.info("Initializing clustering...")
            
            
            reduced_dataset = self.get_dataset_using_pca(
                preprocessed_data, fit=fit
            )
            if fit:
                self.clustering_model = KMeans(
                    n_clusters=3, random_state=42, n_init=10
                ).fit(reduced_dataset)
                labels = self.clustering_model.labels_
            elif self.clustering_model is not None:
                labels = self.clustering_model.predict(reduced_dataset)
            else:
                raise ValueError("KMeans must be fitted before predicting clusters.")

            clustered_data = preprocessed_data.copy()
            clustered_data[TARGET_COLUMN] = labels.astype(int)
            
            logging.info("Clustering is done")
            
            return clustered_data
        
        except Exception as e:
            raise CustomerException(e,sys)



        
