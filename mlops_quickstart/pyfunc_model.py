import pandas as pd
import mlflow
from core import Ranker

class CandidateModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context): self.ranker=Ranker(context.artifacts['frozen'])
    def predict(self, context, model_input, params=None):
        names=self.ranker.names
        if list(model_input.columns)!=['table_id']+names: raise ValueError('Invalid feature order')
        ids,s=self.ranker.rank(model_input['table_id'].to_numpy(),model_input[names].to_numpy())
        return pd.DataFrame({'table_id':ids.astype('int64'),'score':s.astype('float64')})

mlflow.models.set_model(CandidateModel())
