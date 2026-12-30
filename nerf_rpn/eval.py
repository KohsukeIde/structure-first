#
# The AP and recall metrics are adapted from Detectron:
# https://github.com/facebookresearch/Detectron/blob/main/detectron/datasets/voc_eval.py
# https://github.com/facebookresearch/Detectron/blob/main/detectron/datasets/json_dataset_evaluator.py
#

import torch

from .model.fcos.utils import box_iou_3d


def evaluate_box_proposals_recall(proposals_list, proposal_scores_list, gt_boxes_list, thresholds=None, limit=None):
    """
    Evaluate detection proposal recall metrics.
    """

    gt_overlaps = []
    num_pos = 0

    for proposals, scores, gt_boxes in zip(proposals_list, proposal_scores_list, gt_boxes_list):

        ids = torch.argsort(scores, descending=True)
        proposals = proposals[ids]
        scores = scores[ids]

        if proposals.shape[0] == 0 or gt_boxes.shape[0] == 0:
            continue

        num_pos += gt_boxes.shape[0]

        if limit is not None and len(proposals) > limit:
            proposals = proposals[:limit]

        overlaps = box_iou_3d(proposals, gt_boxes)
        _gt_overlaps = torch.zeros(gt_boxes.shape[0])

        for j in range(min(proposals.shape[0], gt_boxes.shape[0])):
            # find which proposal box maximally covers each gt box
            # and get the iou amount of coverage for each gt box
            max_overlaps, argmax_overlaps = overlaps.max(dim=0)

            # find which gt box is 'best' covered (i.e. 'best' = most iou)
            gt_ovr, gt_ind = max_overlaps.max(dim=0)
            assert gt_ovr >= 0
            # find the proposal box that covers the best covered gt box
            box_ind = argmax_overlaps[gt_ind]
            # record the iou coverage of this gt box
            _gt_overlaps[j] = overlaps[box_ind, gt_ind]
            assert _gt_overlaps[j] == gt_ovr
            # mark the proposal box and the gt box as used
            overlaps[box_ind, :] = -1
            overlaps[:, gt_ind] = -1

        # append recorded iou coverage level
        gt_overlaps.append(_gt_overlaps)

    gt_overlaps = (
        torch.cat(gt_overlaps, dim=0) if len(gt_overlaps) else torch.zeros(0, dtype=torch.float32)
    )
    gt_overlaps, _ = torch.sort(gt_overlaps)

    if thresholds is None:
        step = 0.05
        thresholds = torch.arange(0.5, 0.95 + 1e-5, step, dtype=torch.float32)
    recalls = torch.zeros_like(thresholds)
    # compute recall for each iou threshold
    for i, t in enumerate(thresholds):
        recalls[i] = (gt_overlaps >= t).float().sum() / float(num_pos)
    ar = recalls.mean()
    return {
        "ar": ar,
        "recalls": recalls,
        "thresholds": thresholds,
        "gt_overlaps": gt_overlaps,
        "num_pos": num_pos,
    }


def evaluate_box_proposals_ap(proposals_list, proposal_scores_list, gt_boxes_list, iou_thresh=0.25, top_k=None):
    """
    Evaluate detection average precision with a given IoU threshold,
    using Pascal VOC's AP calculation method.
    """

    num_gt = 0

    scene_ids = []
    all_dets = []
    all_scores = []

    for i, (proposals, scores, gt_boxes) in enumerate(zip(proposals_list, proposal_scores_list, gt_boxes_list)):
        if top_k is not None and len(proposals) > top_k:
            ids = torch.argsort(scores, descending=True)[:top_k]
            proposals = proposals[ids]
            scores = scores[ids]

        scene_ids.extend([i] * len(proposals))
        all_dets.append(proposals)
        all_scores.append(scores)
        num_gt += gt_boxes.shape[0]

    scene_ids = torch.tensor(scene_ids, dtype=torch.int64)
    all_dets = torch.cat(all_dets, dim=0)
    all_scores = torch.cat(all_scores, dim=0)

    ids = torch.argsort(all_scores, descending=True)
    all_dets = all_dets[ids]
    all_scores = all_scores[ids]
    scene_ids = scene_ids[ids]
    gt_used = [torch.zeros(len(gt_boxes), dtype=torch.bool) for gt_boxes in gt_boxes_list]

    tp = torch.zeros(len(all_dets), dtype=torch.bool)
    fp = torch.zeros(len(all_dets), dtype=torch.bool)

    for i in range(len(all_dets)):

        overlaps = box_iou_3d(all_dets[i].unsqueeze(0), gt_boxes_list[scene_ids[i]])
        max_overlaps, argmax_overlaps = overlaps.max(dim=1)
        if max_overlaps > iou_thresh:
            if not gt_used[scene_ids[i]][argmax_overlaps]:
                tp[i] = 1
                gt_used[scene_ids[i]][argmax_overlaps] = 1
            else:
                fp[i] = 1
        else:
            fp[i] = 1

    tp = torch.cumsum(tp, dim=0)
    fp = torch.cumsum(fp, dim=0)
    recalls = tp / num_gt
    precisions = tp / (tp + fp)

    # AP calculation from PASCAL VOC
    # first append sentinel values at the end
    mrec = torch.cat((torch.tensor([0.0]), recalls, torch.tensor([1.0])))
    mpre = torch.cat((torch.tensor([0.0]), precisions, torch.tensor([0.0])))

    # compute the precision envelope
    for i in range(mpre.size(0) - 1, 0, -1):
        mpre[i - 1] = torch.max(mpre[i - 1], mpre[i])

    # to calculate area under PR curve, look for points
    # where X axis (recall) changes value
    i = torch.where(mrec[1:] != mrec[:-1])[0]

    # and sum (\Delta recall) * prec
    ap = torch.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

    return {
        "ap": ap,
        "precisions": precisions,
        "recalls": recalls,
        "thresholds": iou_thresh,
        "num_det": tp + fp,
    }
