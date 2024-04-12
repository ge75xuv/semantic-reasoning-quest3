#%%
#!/usr/bin/env python3

import copy

import numpy as np
import cv2
from object_dict import object_dict

import detectron2
from detectron2.utils.logger import setup_logger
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

    def mask_gradient(self, mask):
        number_true_start = np.count_nonzero(np.uint8(mask))
        number_true_iteration = copy.deepcopy(number_true_start)
        while number_true_iteration > 0.5*number_true_start:
            # Mask has to be a float beacuse gradient can have negative values.
            float_mask = np.float64(mask) # Uint8 can be a problem
            sobelx = cv2.Sobel(src=float_mask, ddepth=cv2.CV_64F, dx=1, dy=0, ksize=5) # Sobel Edge Detection on the X axis
            sobely = cv2.Sobel(src=float_mask, ddepth=cv2.CV_64F, dx=0, dy=1, ksize=5) # Sobel Edge Detection on the Y axis
            # sobelx-y must be uint8 to be proccessed with bitwise operators
            sobelx = np.uint8(np.abs(sobelx))
            sobelx[sobelx>0] = 255
            sobely = np.uint8(np.abs(sobely))
            sobely[sobely>0] = 255
            edges = cv2.bitwise_or(sobelx,sobely)
            # edges = np.nan_to_num(edges)
            # float_mask = cv2.bitwise_xor(float_mask,edges)
            not_edges = cv2.bitwise_not(edges)
            mask = cv2.bitwise_and(np.uint8(mask)*255, not_edges)
            number_true_iteration = np.count_nonzero(mask)
        return mask>0
    
    def mask2ind(self, masks): # Deprecated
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
    
    def mask2ind2(self, mask):
        ind_mask = np.reshape(mask, (-1), order='C')
        # Mask is for masking world_coords_frame       [x0 y0 z0
        # Observe world_coords_frame, it is row        x1 y0 z1
        # major ordering, considering x changes first  x2 y0 z0]
        # Therefore the order of the reshape is 'C' row major
        return ind_mask

    def get_color(self, pred_classes, idx):
        cls = pred_classes[idx]
        if cls in object_dict.keys():
            print(f'Object is a {object_dict[cls][0]}')
            return True, object_dict[cls][1]
        else:
            return False, None

    def erode_mask(self, mask): # Not used
        binary_mask = np.uint8(mask) * 255
        kernel = np.ones((3,3), np.uint8)
        eroded_mask = cv2.erode(binary_mask, kernel, iterations=2)
        eroded_mask_bool = (eroded_mask > 0)
        return eroded_mask_bool.flatten() # shape (N,)
    
    def print_detected_objs(self, list_of_obj):
        objs = []
        for obj in list_of_obj:
            try:
                objs.append(object_dict[obj][0])
            except KeyError:
                continue
        print(f'These objects are detected: {objs}')
        
#%%
if __name__ == '__main__':
    setup_logger()
    # im = cv2.imread('src/image_class/image/test_image.jpg')
    im = cv2.imread('../image/test_image2.jpg')
    instance = Detector2()
    outputs, out = instance.segment_image(im)
    masks = outputs['instances'].pred_masks
    masks = masks.to('cpu').numpy()
    # ind_masks = instance.mask2ind(masks)
    smaller_mask = instance.mask_gradient(masks[0])
    cv2.imshow('S',np.uint8(smaller_mask)*255)
    cv2.waitKey(10000)
    cv2.imshow('Original',np.uint8(masks[0])*255)
    cv2.waitKey(10000)
    if False:
        ind_mask = instance.mask2ind2(masks[0])
        ind_mask = instance.erode_mask(ind_mask)
        im_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        
        # Masking on matrix
        im_masked = im_gray * np.uint8(masks[0])
        
        # Masking with vector
        im_vec = np.reshape(im_gray, (-1,1), order='C')
        im_masked_vec = im_vec.T * ind_mask[:,None].T
        im_masked_vec = np.reshape(im_masked_vec.T, im_gray.shape, order='C')
        
        cv2.imshow('Test', im_masked_vec)
        cv2.waitKey(0)

        from mesh_processor import MeshProcessor
        from matplotlib.pyplot import plot as plt

        meshpro = MeshProcessor()
        masked_frame = meshpro.start_frame_pose.T * ind_mask[:,None].T
        masxxxx = meshpro.start_frame_pose[ind_mask]
        z_values = masked_frame[2,:] * 1e5
        gray_image = np.reshape(z_values, im_gray.shape, order='C')

        # plt(masked_frame[0,:], masked_frame[1,:])
        plt(masxxxx[:,0], masxxxx[:,1])
        # cv2.imshow('Result', out.get_image()[:, :, ::-1])
        # cv2.waitKey(0)
# %%
