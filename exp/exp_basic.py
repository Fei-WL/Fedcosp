import os
import torch
from models import CNNLSTM, WDCNN, GraphformerTFCE, GraphformerTFCE_v2, GraphformerCE, GraphAttentionConv, Convformer_NSE, CLFormer, Liconvformer, Graphformer_CL, GraphV3_CLV1_Patch, GraphformerV3_CLV1, GraphformerV5, PatchGraph, GraphformerV4, GraphformerV3, GraphformerV2, Graphformer2, Graphformer, Autoformer, Transformer, TimesNet, Nonstationary_Transformer, DLinear, FEDformer, \
    Informer, LightTS, Reformer, ETSformer, Pyraformer, PatchTST, MICN, Crossformer, FiLM, iTransformer, \
    Koopa, TiDE, FreTS, TimeMixer, TSMixer, SegRNN, MambaSimple, Mamba, TemporalFusionTransformer


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'CNNLSTM': CNNLSTM,
            'WDCNN': WDCNN,
            'GraphformerTFCE': GraphformerTFCE,
            'GraphformerTFCE_v2': GraphformerTFCE_v2,
            'GraphformerCE': GraphformerCE,
            'GraphAttentionConv': GraphAttentionConv,
            'Convformer_NSE': Convformer_NSE,
            'CLFormer': CLFormer,
            'Liconvformer': Liconvformer,
            'Graphformer_CL': Graphformer_CL,
            'GraphV3_CLV1_Patch': GraphV3_CLV1_Patch,
            'GraphformerV3_CLV1': GraphformerV3_CLV1,
            'GraphformerV5': GraphformerV5,
            'PatchGraph': PatchGraph,
            'GraphformerV4': GraphformerV4,
            'GraphformerV3': GraphformerV3,
            'GraphformerV2': GraphformerV2,
            'Graphformer2': Graphformer2,
            'Graphformer': Graphformer,
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Nonstationary_Transformer': Nonstationary_Transformer,
            'DLinear': DLinear,
            'FEDformer': FEDformer,
            'Informer': Informer,
            'LightTS': LightTS,
            'Reformer': Reformer,
            'ETSformer': ETSformer,
            'PatchTST': PatchTST,
            'Pyraformer': Pyraformer,
            'MICN': MICN,
            'Crossformer': Crossformer,
            'FiLM': FiLM,
            'iTransformer': iTransformer,
            'Koopa': Koopa,
            'TiDE': TiDE,
            'FreTS': FreTS,
            'MambaSimple': MambaSimple,
            'Mamba': Mamba,
            'TimeMixer': TimeMixer,
            'TSMixer': TSMixer,
            'SegRNN': SegRNN,
            'TemporalFusionTransformer': TemporalFusionTransformer
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)
        print(self.model)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
