import torch
from nnunet_mednext import create_mednext_v1
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class GCTUNet(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(
        architecture_class_name,
        arch_init_kwargs,
        arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision=True,
    ):
        kwargs = dict(arch_init_kwargs, deep_supervision=enable_deep_supervision)
        return nnUNetTrainer.build_network_architecture(
            architecture_class_name,
            kwargs,
            arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision,
        )

    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        unpack_dataset=True,
        device=torch.device("cuda"),
    ):
        super().__init__(
            plans, configuration, fold, dataset_json, unpack_dataset, device
        )
        self.initial_lr = 0.01
        self.num_epochs = 1000
        self.num_iterations_per_epoch = 250


class GCTMedNeXt(GCTUNet):
    def __init__(
        self,
        plans,
        configuration,
        fold,
        dataset_json,
        unpack_dataset=True,
        device=torch.device("cuda"),
    ):
        super().__init__(
            plans, configuration, fold, dataset_json, unpack_dataset, device
        )
        self.num_epochs = 250
        self.enable_deep_supervision = False

    @staticmethod
    def build_network_architecture(
        architecture_class_name,
        arch_init_kwargs,
        arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision=True,
    ):
        return create_mednext_v1(
            num_input_channels,
            num_output_channels,
            "S",
            kernel_size=3,
            deep_supervision=False,
        )

    def set_deep_supervision_enabled(self, enabled):
        return
