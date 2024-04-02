#%%
#!/usr/bin/env python3

import detectron2
from detectron2.utils.logger import setup_logger

import numpy as np
import os, json, cv2, random
#from google.colab.patches import cv2_imshow

from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
#%%
class Detector2():

    # cfg = None

    def __init__(self):
        self.cfg = get_cfg()
        # add project-specific config (e.g., TensorMask) here if you're not running a model in detectron2's core library
        # cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        self.cfg.merge_from_file(model_zoo.get_config_file("COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml"))
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # set threshold for this model
        # Find a model from detectron2's model zoo. You can use the https://dl.fbaipublicfiles... url as well
        self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-PanopticSegmentation/panoptic_fpn_R_50_3x.yaml")

    def segment_image(self, im):
        
        predictor = DefaultPredictor(self.cfg)
        outputs = predictor(im)

        # We can use `Visualizer` to draw the predictions on the image.
        v = Visualizer(im[:, :, ::-1], MetadataCatalog.get(self.cfg.DATASETS.TRAIN[0]), scale=1.2)
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
        return outputs, out

    def mask2subs(self, mask): # Not used
        y_max = mask.shape[0]
        y, x = np.nonzero(mask)
        y = y_max - y
        y = np.reshape(y, (-1,1))
        x = np.reshape(x, (-1,1))
        pix = np.concatenate((y, x), axis=1)
        return pix

    def mask2ind(self, masks):
        height = masks.shape[1] * masks.shape[2]
        width = masks.shape[0]
        ind_masks = np.zeros((height, width), dtype=bool)
        for i, mask in enumerate(masks):
            ind_masks[:,i] = np.reshape(mask, (-1), order='C')
            # Mask is for masking world_coords_frame       [x0 y0 z0
            # Observe world_coords_frame, it is row        x1 y0 z1
            # major ordering, considering x changes first  x2 y0 z0]
            # Therefore the order of the reshape is 'C' row major
        return ind_masks
#%%
if __name__ == '__main__':
    setup_logger()
    # im = cv2.imread('src/image_class/image/test_image.jpg')
    im = cv2.imread('../image/test_image.jpg')
    instance = Detector2()
    outputs, out = instance.segment_image(im)
    masks = outputs['instances'].pred_masks
    masks = masks.to('cpu').numpy()
    ind_masks = instance.mask2ind(masks)
    # cv2.imshow('Result', out.get_image()[:, :, ::-1])
    # cv2.waitKey(0)
# %%
