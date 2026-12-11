'''
Multicomponent message-passing neural network for rejection prediction (built on the bundled chemprop package).

Inputs per record: the solute and solvent molecular graphs (bond message passing, one block per component) and the
extra features of rejection_model.features. The continuous extras are standardized (scaler fitted on the training
set and stored in the checkpoint) and appended, together with the categorical extras, to the atom features of both
graphs. Graph embeddings (mean aggregation) of the two components are concatenated and passed to a feed-forward
regression head. The target (rejection) is standardized during training; predictions are returned as rejection,
clipped at 1.
'''
import os
import re

import numpy as np
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from rdkit import Chem
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from chemprop import data, nn
from chemprop.conf import DEFAULT_ATOM_FDIM
from chemprop.featurizers import MultiHotAtomFeaturizer, SimpleMoleculeMolGraphFeaturizer
from chemprop.models import multi
from chemprop.nn import metrics

# Dataloader workers; override with the MEPROM_NUM_WORKERS environment variable (e.g. 0 on small machines)
N_WORKERS = int(os.environ.get('MEPROM_NUM_WORKERS', 8))
MONITOR = 'val_loss_weighted'   # weighted validation loss (loss weights of the validation set), checkpoint selection


## -- DATASET -- ##

class RejectionDataset:
    '''
    Records of a data frame as chemprop multicomponent datapoints. The extra features (continuous + categorical, in
    the given order) are tiled over the atoms of every component (atom-level extra features, V_f).
    Records with a 'rejection' column are targets (with loss weights from 'loss_weight').
    '''
    def __init__(self, dataframe, smiles_columns, extra_continuous_columns, extra_categorical_columns, target_column,
                 loss_weight_column='loss_weight'):
        self.data_df = dataframe
        self.smiles_columns = smiles_columns
        self.extra_continuous_columns = extra_continuous_columns
        self.extra_categorical_columns = extra_categorical_columns
        self.extra_feature_columns = extra_continuous_columns + extra_categorical_columns
        self.target_column = target_column
        self.loss_weight_column = loss_weight_column
        self.extra_dim = len(self.extra_feature_columns)
        self.extra_ds = self.data_df.loc[:, self.extra_feature_columns].values
        self.build_datapoints()

    def build_datapoints(self):
        smiss = self.data_df.loc[:, self.smiles_columns].values
        # V_fs[i]: per-atom extra features of component i, rebuilt from the current (scaled) extras
        self.V_fs = []
        for i in range(len(self.smiles_columns)):
            expanded = []
            for smi, desc in zip(self.data_df[self.smiles_columns[i]].astype(str).tolist(), self.extra_ds):
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f'Invalid SMILES: {smi}')
                desc = np.array(desc).squeeze()
                if desc.ndim != 1:
                    raise ValueError(f'Expected 1D extra features, got shape {desc.shape}')
                expanded.append(np.tile(desc, (mol.GetNumAtoms(), 1)))
            self.V_fs.append(expanded)

        self.has_targets = self.target_column[0] in self.data_df.columns
        if self.has_targets:
            targets = self.data_df.loc[:, self.target_column].values
            weights = self.data_df.loc[:, self.loss_weight_column].values
            self.all_data = [[data.MoleculeDatapoint.from_smi(smis[0], y, V_f=V_f, weight=w)
                              for smis, y, V_f, w in zip(smiss, targets, self.V_fs[0], weights)]]
        else:
            self.all_data = [[data.MoleculeDatapoint.from_smi(smis[0], V_f=V_f) for smis, V_f in zip(smiss, self.V_fs[0])]]
        self.all_data += [[data.MoleculeDatapoint.from_smi(smis[i], V_f=V_f) for smis, V_f in zip(smiss, self.V_fs[i])]
                          for i in range(1, len(self.smiles_columns))]

    def scale_extra_features(self, extra_scaler):
        scaled = extra_scaler.transform(self.data_df[self.extra_continuous_columns].values)
        self.extra_ds = np.concatenate([scaled, self.data_df[self.extra_categorical_columns].values], axis=1)
        self.build_datapoints()

    def create_mcdset(self, featurizer):
        self.mol_datasets = [data.MoleculeDataset(d, featurizer) for d in self.all_data]
        self.mol_mcdset = data.MulticomponentDataset(self.mol_datasets)


def build_featurizer(extra_atom_fdim):
    '''chemprop's default (v2) multi-hot atom featurizer, extended by the atom-level extra features.'''
    return SimpleMoleculeMolGraphFeaturizer(atom_featurizer=MultiHotAtomFeaturizer.v2(), extra_atom_fdim=extra_atom_fdim)


## -- MODEL -- ##

class MultilayerMulticomponentMPNN(multi.MulticomponentMPNN):
    '''One message-passing block per SMILES component (own depth and width), mean aggregation, regression FFN.'''
    def __init__(self,
                 n_smiles_components,
                 n_mp_layers,
                 hidden_dim_mp,
                 hidden_dim_ffn=128,
                 n_layers=3,
                 dropout=0.1,
                 scaler=None,
                 extra_scaler=None,
                 extra_scaler_params=None,
                 extra_features_dim=0,
                 atom_features_dim=None,
                 activation='relu',
                 learning_rate=1e-4,
                 message_passing='atom',
                 aggregation='mean',
                 ):
        MessagePassingClass = nn.AtomMessagePassing if message_passing == 'atom' else nn.BondMessagePassing
        mcmp = nn.MulticomponentMessagePassing(
            blocks=[MessagePassingClass(d_h=hidden_dim_mp[i], d_v=atom_features_dim, bias=True, depth=n_mp_layers[i],
                                        undirected=True, dropout=dropout, activation=activation)
                    for i in range(n_smiles_components)],
            n_components=n_smiles_components)

        if aggregation == 'mean':
            agg = nn.MeanAggregation()
        elif aggregation == 'sum':
            agg = nn.SumAggregation()
        else:
            raise ValueError(f"Unsupported aggregation type: {aggregation}. Use 'mean' or 'sum'.")

        ffn = nn.RegressionFFN(input_dim=mcmp.output_dim + extra_features_dim, hidden_dim=hidden_dim_ffn,
                               n_layers=n_layers, dropout=dropout,
                               output_transform=nn.UnscaleTransform.from_standard_scaler(scaler),
                               activation=activation)

        super().__init__(mcmp, agg, ffn, metrics=[metrics.RMSEMetric(), metrics.MAEMetric(), metrics.R2Metric()],
                         init_lr=learning_rate)

        if extra_scaler is not None:
            extra_scaler_params = {'mean': extra_scaler.mean_.tolist(), 'scale': extra_scaler.scale_.tolist()}
        self.extra_scaler = extra_scaler
        self.extra_scaler_params = extra_scaler_params
        self.save_hyperparameters(ignore=['extra_scaler'])

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, **kwargs):
        '''Rebuilds the model (architecture, target scaler, extra-feature scaler) from the checkpoint hyperparameters.'''
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device)
        hp = checkpoint['hyper_parameters']

        extra_scaler = None
        if hp.get('extra_scaler_params') is not None:
            extra_scaler = StandardScaler()
            extra_scaler.mean_ = np.array(hp['extra_scaler_params']['mean'])
            extra_scaler.scale_ = np.array(hp['extra_scaler_params']['scale'])

        n = hp.get('n_smiles_components', 2)
        model = cls(n_smiles_components=n,
                    n_mp_layers=hp.get('n_mp_layers', [2] * n),
                    hidden_dim_mp=hp.get('hidden_dim_mp', [128] * n),
                    hidden_dim_ffn=hp.get('hidden_dim_ffn', 128),
                    n_layers=hp.get('n_layers', 3),
                    dropout=hp.get('dropout', 0.1),
                    scaler=hp.get('scaler', None),
                    extra_scaler=extra_scaler,
                    extra_scaler_params=hp.get('extra_scaler_params', None),
                    extra_features_dim=hp.get('extra_features_dim', 0),
                    atom_features_dim=hp.get('atom_features_dim', DEFAULT_ATOM_FDIM),
                    learning_rate=hp.get('learning_rate', 1e-4),
                    activation=hp.get('activation', 'relu'),
                    message_passing=hp.get('message_passing', 'atom'),
                    aggregation=hp.get('aggregation', 'mean'))
        model.load_state_dict(checkpoint['state_dict'], strict=kwargs.get('strict', True))
        return model


class ValLossHistory(Callback):
    '''Monitored validation loss after every training epoch.'''
    def __init__(self, monitor=MONITOR):
        super().__init__()
        self.monitor = monitor
        self.values = []

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.state.fn != 'fit':
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is not None:
            self.values.append(float(value))


def epoch_from_checkpoint_path(path):
    '''Number of trained epochs (epoch index + 1) from a checkpoint name '...-epoch=NN-...', or None.'''
    m = re.search(r'epoch=(\d+)', str(path))
    return int(m.group(1)) + 1 if m else None


## -- TRAINER / PREDICTOR -- ##

class RejectionPredictor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'

    def train(self, train_dataset, val_dataset, model_name, checkpoint_dir, log_dir='logs', n_smiles_components=2,
              n_mp_layers=(2, 2), hidden_dim_mp=(128, 128), hidden_dim_ffn=128, n_ffn_layers=3, dropout=0.1,
              epochs=150, learning_rate=1e-4, activation='relu', message_passing='atom', aggregation='mean'):
        '''
        Trains one model; the checkpoint with the lowest weighted validation loss is kept (checkpoint_dir) and
        reloaded as self.model. Returns the validation metrics of the reloaded model.
        '''
        # Extra-feature scaler fitted on the training set, applied to training and validation records
        self.extra_scaler = StandardScaler().fit(train_dataset.data_df.loc[:, train_dataset.extra_continuous_columns].values)
        train_dataset.scale_extra_features(self.extra_scaler)
        val_dataset.scale_extra_features(self.extra_scaler)

        self.featurizer = build_featurizer(train_dataset.extra_dim)
        train_dataset.create_mcdset(self.featurizer)
        val_dataset.create_mcdset(self.featurizer)

        # Target scaler fitted on the training set
        self.scaler = train_dataset.mol_mcdset.normalize_targets()
        val_dataset.mol_mcdset.normalize_targets(self.scaler)

        self.model = MultilayerMulticomponentMPNN(
            n_smiles_components=n_smiles_components, n_mp_layers=list(n_mp_layers), hidden_dim_mp=list(hidden_dim_mp),
            hidden_dim_ffn=hidden_dim_ffn, n_layers=n_ffn_layers, dropout=dropout, scaler=self.scaler,
            extra_scaler=self.extra_scaler, learning_rate=learning_rate, extra_features_dim=0,
            atom_features_dim=self.featurizer.atom_fdim, activation=activation, message_passing=message_passing,
            aggregation=aggregation).to(self.device)

        checkpoint_callback = ModelCheckpoint(dirpath=checkpoint_dir, filename=model_name + '-{epoch:02d}-{' + MONITOR + ':.2f}',
                                              save_top_k=1, monitor=MONITOR, mode='min')
        history = ValLossHistory()
        trainer = pl.Trainer(callbacks=[checkpoint_callback, history], logger=TensorBoardLogger(log_dir, name=model_name),
                             enable_checkpointing=True, enable_progress_bar=False, accelerator=self.accelerator,
                             devices=1, max_epochs=epochs)
        train_loader = data.build_dataloader(train_dataset.mol_mcdset, num_workers=N_WORKERS)
        val_loader = data.build_dataloader(val_dataset.mol_mcdset, shuffle=False, num_workers=N_WORKERS)
        trainer.fit(model=self.model, train_dataloaders=train_loader, val_dataloaders=val_loader)

        self.best_model_path = checkpoint_callback.best_model_path
        self.best_epoch = epoch_from_checkpoint_path(self.best_model_path)
        self.val_history = history.values
        self.model = MultilayerMulticomponentMPNN.load_from_checkpoint(self.best_model_path)

        results = trainer.validate(self.model, dataloaders=val_loader)[0]
        scale = self.model.predictor.output_transform.scale.numpy()
        return {'val_rmse_scaled': results['val/rmse'], 'val_mae_scaled': results['val/mae'], 'val_r2': results['val/r2'],
                'val_rmse': (results['val/rmse'] * scale).item(), 'val_mae': (results['val/mae'] * scale).item()}

    def predict(self, dataset, column, checkpoint_path=None):
        '''
        Predicts the rejection of the dataset records with self.model (or the model of checkpoint_path) and writes it
        (clipped at 1) to dataset.data_df[column]. Returns (rmse, mae, r2) if the records have measured rejections.
        '''
        if checkpoint_path is not None:
            self.model = MultilayerMulticomponentMPNN.load_from_checkpoint(checkpoint_path)
        if self.model.extra_scaler is None:
            raise ValueError('No extra-feature scaler found in the model.')
        if len(dataset.data_df) == 0:
            return None, None, None

        self.featurizer = build_featurizer(dataset.extra_dim)
        expected = self.model.hparams.get('atom_features_dim', None)
        if expected is not None and expected != self.featurizer.atom_fdim:
            raise ValueError(f'Atom feature dimension {self.featurizer.atom_fdim} does not match the model ({expected}).')
        dataset.scale_extra_features(self.model.extra_scaler)
        dataset.create_mcdset(self.featurizer)
        loader = data.build_dataloader(dataset.mol_mcdset, shuffle=False, num_workers=N_WORKERS)

        with torch.inference_mode():
            trainer = pl.Trainer(logger=False, enable_progress_bar=False, accelerator=self.accelerator, devices=1)
            preds = np.concatenate(trainer.predict(self.model, loader), axis=0)

        dataset.data_df[column] = preds
        dataset.data_df[column] = dataset.data_df[column].clip(upper=1.0)

        if not dataset.has_targets:
            return None, None, None
        y = dataset.data_df['rejection'].values
        return root_mean_squared_error(y, preds), mean_absolute_error(y, preds), r2_score(y, preds)
