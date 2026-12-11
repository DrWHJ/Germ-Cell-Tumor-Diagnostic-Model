import sys

from nnunetv2.inference import predict_from_raw_data
from nnunetv2.run import run_training
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

from gct_pipeline.segmentation.trainers import GCTMedNeXt, GCTUNet


def locate(folder, name, module):
    return {"GCTMedNeXt": GCTMedNeXt, "GCTUNet": GCTUNet}.get(
        name
    ) or recursive_find_python_class(folder, name, module)


if __name__ == "__main__":
    run_training.recursive_find_python_class = locate
    predict_from_raw_data.recursive_find_python_class = locate
    {
        "train": run_training.run_training_entry,
        "predict": predict_from_raw_data.predict_entry_point_modelfolder,
    }[sys.argv.pop(1)]()
