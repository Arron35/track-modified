import random

from matplotlib import pyplot as plt
from tqdm import tqdm

from models.utils.track4d_utils import filter_moving_boxes_det, get_bbx_param, \
    get_gt_flow_new, obj_centre, filter_object_points, map_gt_objects

from losses import *
from models.track4d import Affinity
from vod.configuration.file_locations import VodTrackLocations
from vod.frame.data_loader import FrameDataLoader
from vod.frame.transformations import FrameTransformMatrix
from sklearn.metrics import classification_report, accuracy_score

def train_one_epoch(args, net, train_loader, opt, mode, ep):
    if mode == 'train':
        net.train()
        aff_net = Affinity().cuda()
        aff_net.train()
    elif mode == 'val':
        net.eval()
        aff_net = Affinity().cuda()
        aff_net.eval()

    num_examples, total_loss, loss_items, trk_met, seg_met, flow_met, cls_met = epoch(args, net, train_loader, opt=opt,
                                                                             mode=mode, ep_num=ep)

    total_loss = total_loss * 1.0 / num_examples

    for l in loss_items:
        for i in range(len(loss_items[l])):
            loss_items[l][i] = loss_items[l][i]
        loss_items[l] = np.mean(np.array(loss_items[l]))
    for key in seg_met.keys():
        seg_met[key] = seg_met[key] / num_examples
    print('segmentation: ', seg_met)
    for key in flow_met.keys():
        flow_met[key] = flow_met[key] / num_examples
    print('scene flow: ', flow_met)

    return total_loss, loss_items


def epoch(args, net, train_loader, ep_num=None, opt=None, mode='train'):
    num_examples = 0
    total_loss = 0

    # --- 在此处添加列表 ---
    all_gt_labels = []
    all_pred_labels = []
    # --- 修改结束 ---

    if args.model == 'track4d_radar':
        loss_items = {
            'Loss': [],
            'SceneFlowLoss': [],
            'SegLoss': [],
            'TrackingLoss': [],
            'ClassificationLoss': []
        }
    else:
        raise NotImplementedError

    objects_prev = dict()
    mappings_prev = dict()
    h = None

    trk_met = dict()
    seg_met = dict()
    flow_met = dict()

    # --- (1.C / 3.A 整合版) ---
    # 在此处定义 *唯一* 的类别映射
    CLASS_MAP = {
        # 类别 0: 'Car' (四轮车)
        'Car': 0, 'truck': 0, 'other_vehicle': 0,
        # 类别 1: 'Pedestrian' (行人)
        'Pedestrian': 1, 'human_depiction': 1,
        # 类别 2: 'Cyclist' (骑行者/两轮车)
        'Cyclist': 2, 'rider': 2, 'bicycle': 2, 'motor': 2,
        'moped_scooter': 2, 'ride_other': 2, 'ride_uncertain': 2
    }
    # --- 修改结束 ---

    pbar = tqdm(enumerate(train_loader), total=len(train_loader))
    for i, data in pbar:
        if args.model == 'track4d_radar':
            pc1, pc2, ft1, ft2, pc1_compensated, index, seq, ego_motion, pc_last_lidar, pc0_lidar, pc1_lidar, is_new_seq = data

            if is_new_seq:
                objects_prev = dict()
                lives_obj_prev = dict()
                mappings_prev = dict()
                h = None

            pc1 = pc1.permute(0, 2, 1)[:, :3, :].cuda()
            pc2 = pc2.permute(0, 2, 1)[:, :3, :].cuda()
            ft1 = ft1.permute(0, 2, 1)[:, 0:2, :].cuda()
            ft2 = ft2.permute(0, 2, 1)[:, 0:2, :].cuda()
            pc1_compensated = pc1_compensated.permute(0, 2, 1)[:, :3, :].cuda()
            index = int(index)

            kitti_locations = VodTrackLocations(root_dir=args.dataset_path,
                                                output_dir=args.dataset_path,
                                                frame_set_path="",
                                                pred_dir="",
                                                )

            frame_data_0 = FrameDataLoader(kitti_locations=kitti_locations,
                                           frame_number=str(index).zfill(5))
            frame_data_1 = FrameDataLoader(kitti_locations=kitti_locations,
                                           frame_number=str(index - 1).zfill(5))

            try:
                import dataset_classes.track_vod_3d as vod_data
                labels1 = vod_data.load_labels(frame_data_0.raw_tracking_labels, index)
                labels2 = vod_data.load_labels(frame_data_1.raw_tracking_labels, index - 1)

                transforms1 = FrameTransformMatrix(frame_data_0)
                transforms2 = FrameTransformMatrix(frame_data_1)

                lbl1 = labels1.data[index]
                lbl2 = labels2.data[index - 1]

                lbl1_mov = filter_moving_boxes_det(frame_data_0.raw_detection_labels, lbl1)
                lbl2_mov = filter_moving_boxes_det(frame_data_1.raw_detection_labels, lbl2)

                # --- 这是添加的代码 ---
                # 检查两个标签文件是否都为空
                # 'filter_moving_boxes_det' 会为我们的空 label_2 文件返回一个空的 dict/list
                # 如果任意一帧是空的，我们就跳过这个 (F-1, F) 帧对
                if not lbl1_mov or not lbl2_mov:
                    continue  # 跳过这个训练迭代
                # --- 添加代码结束 ---

            except:
                continue

            lbl1 = lbl1_mov
            lbl2 = lbl2_mov

            batch_size = pc1.size(0)
            num_examples += batch_size

        if args.model == 'track4d_radar':
            gt_mov_pts1, gt_cls1, gt_objs1, objs_idx1, objs_centre1, cls_obj_id1, boxes1, objs_combined1, objs_idx_combined1, objs_centre_combined1 = filter_object_points(
                args, lbl1, pc1, transforms1)
            gt_mov_pts2, gt_cls2, gt_objs2, objs_idx2, objs_centre2, cls_obj_id2, boxes2, objs_combined2, objs_idx_combined2, objs_centre_combined2 = filter_object_points(
                args, lbl2, pc2, transforms2)

            gt_flow = get_gt_flow_new(objs_centre1, objs_centre2, gt_cls1, cls_obj_id1, cls_obj_id2, pc1,
                                      pc1_compensated, boxes1, boxes2)
            gt_objs1 = objs_combined1
            objs_idx1 = objs_idx_combined1
            objs_centre1 = objs_centre_combined1

            # --- START OF MODIFICATION (3.A) ---
            # 创建一个从 GT-ID 到类别索引的映射

            # 1. 定义类别 (现在已经改到循环外)
            gt_class_labels = dict()
            # lbl1 是一个 {obj_id: label_object} 字典
            # gt_objs1 是一个 {obj_id: tensor} 字典, 它是 lbl1 的子集
            for gt_id, gt_obj in gt_objs1.items():
                if gt_id in lbl1:
                    obj_type = lbl1[gt_id].type
                    if obj_type in CLASS_MAP:
                        # 类别有效，存储其索引
                        gt_class_labels[gt_id] = CLASS_MAP[obj_type]
                    else:
                        # 类别无效 (例如 'DontCare'), 存储 -1
                        # loss 函数 (loss.py) 将会跳过 -1
                        gt_class_labels[gt_id] = -1
                else:
                    # 这种情况不应该发生，但作为保险
                    gt_class_labels[gt_id] = -1
            # --- END OF MODIFICATION (3.A) ---

            # --- START OF MODIFICATION (3.B) ---
            # 捕获第11个返回值: class_logits
            h, pc1_wrap, cls, aff_list, aff_mat, assig, confs, objects, timeout_obj_curr, objects_curr, class_logits = net(pc1, pc2,
                                                                                                                           ft1, ft2,
                                                                                                                           h,
                                                                                                                           objects_prev)
            # --- END OF MODIFICATION (3.B) ---

            cls_mask = torch.where(cls.squeeze(0).squeeze(0) > 0.50, 1, 0)

            mappings_curr, mappings_inv = map_gt_objects(objs_centre1, gt_objs1, objects)

            seg_met_f = eval_motion_seg(cls_mask.float(), gt_cls1.float())
            for key in seg_met_f.keys():
                if key not in seg_met:
                    seg_met[key] = 0
                seg_met[key] += seg_met_f[key]

            flow_met_f = eval_scene_flow(pc1, pc1_wrap, gt_flow, cls)
            for key in flow_met_f.keys():
                if key not in flow_met:
                    flow_met[key] = 0
                flow_met[key] += flow_met_f[key]

            pretrain = True if ep_num < args.pretrain_epochs else False
            # pretrain = True if ep_num // 2 == 0 else False
            # pretrain = True if ep_num // 1 == 0 else False

            # --- START OF MODIFICATION (3.C) ---
            # 将 class_logits 和 gt_class_labels 传递给损失函数
            loss, items = track_4d_loss(objects_prev, objects, mappings_prev, mappings_curr, mappings_inv, lbl1,
                                        lbl2, pc1,
                                        pc2, pc1_wrap, cls, gt_flow, aff_list, gt_mov_pts1, gt_cls1, gt_objs1,
                                        objs_idx1, objs_centre1,
                                        pretrain=pretrain,
                                        class_logits=class_logits,
                                        gt_class_labels=gt_class_labels)
            # --- END OF MODIFICATION (3.C) ---

            # --- (1.D) 在此处添加评估标签收集逻辑 ---
            if mode == 'eval':
                # mappings_curr 是 {gt_id: pred_id}
                for gt_id, pred_id in mappings_curr.items():

                    # 1. 获取真值(GT)标签 (并从13类压缩到3类)
                    if gt_id not in lbl1:
                        continue  # 真值ID不在原始标签中

                    gt_class_str = lbl1[gt_id].type

                    if gt_class_str in CLASS_MAP:
                        gt_class_idx = CLASS_MAP[gt_class_str]
                    else:
                        continue  # 跳过 'DontCare', 'bicycle_rack' 等我们不关心的类别

                    # 2. 获取预测(Pred)标签
                    if pred_id in class_logits:
                        obj_logits = class_logits[pred_id]
                        pred_class_idx = torch.argmax(obj_logits).item()
                    else:
                        continue  # 预测的ID没有分类结果

                    # 3. 存储这对标签
                    all_gt_labels.append(gt_class_idx)
                    all_pred_labels.append(pred_class_idx)
            # --- 修改结束 ---

            pbar.set_postfix({key: value.item() for key, value in items.items()})
            objects_prev = dict()
            for key, obj in objects.items():
                objects_prev[key] = obj.clone().detach()
            mappings_prev = mappings_curr
            if h != None:
                h = h.detach()

            if mode == 'eval':
                # --- START OF MODIFICATION (4.A) ---
                # 定义一个从索引到字符串的反向映射
                # 这应该与你 (步骤 3.A) 中的 CLASS_MAP 相反
                REVERSE_CLASS_MAP = {
                    0: 'Car',
                    1: 'Pedestrian',
                    2: 'Cyclist'
                }
                # --- END OF MODIFICATION (4.A) ---

                # export tracking results
                from pathlib import Path
                Path("./results/" + seq[0]).mkdir(parents=True, exist_ok=True)
                file = open("./results/" + seq[0] + '/' + str(index).zfill(5) + '.txt', 'w+')
                idx = -1
                for obj_id, obj in objects.items():
                    idx += 1

                    # --- START OF MODIFICATION (4.B) ---
                    # 不再使用 "NA", 而是从我们的 class_logits
                    # (在上面由 net(...) 返回) 中获取预测结果

                    pred_class_str = "NA"  # 默认值

                    # 检查这个物体ID是否在我们的分类结果字典中
                    if obj_id in class_logits:
                        # 1. 获取这个物体的 logits (例如 [0.1, 0.2, 5.0])
                        obj_logits = class_logits[obj_id]

                        # 2. 找到分数最高的索引 (例如 2)
                        pred_class_idx = torch.argmax(obj_logits).item()

                        # 3. 转换回字符串 (例如 'Cyclist')
                        pred_class_str = REVERSE_CLASS_MAP.get(pred_class_idx, "NA")

                    result_str = pred_class_str  # 使用我们预测的类别
                    # --- END OF MODIFICATION (4.B) ---

                    result_str += " 1"
                    result_str += " -1"
                    result_str += " -1"
                    result_str += " " + str(float(confs[idx]))
                    result_str += " " + str(obj_id)
                    for i in range(obj.size(2)):
                        result_str += " " + str(float(obj[0, 3, i]))
                        result_str += " " + str(float(obj[0, 4, i]))
                        result_str += " " + str(float(obj[0, 5, i]))
                    result_str += "\n"
                    file.writelines(result_str)

                pc1 = pc1.cpu()
                pc2 = pc2.cpu()
                ft1 = ft1.cpu()
                ft2 = ft2.cpu()
                pc1_compensated = pc1_compensated.cpu()

                mov_mask = (cls > 0.5).squeeze(0).cpu()
                pc1_mov = pc1[:, :, mov_mask]

                bbxs1 = []
                cors1 = []
                for idx, obj in lbl1.items():
                    bbox = get_bbx_param([obj.h, obj.w, obj.l, obj.x, obj.y, obj.z, obj.ry], transforms1, 'radar')
                    bbxs1.append(bbox)
                    cor = np.asarray(bbox.get_box_points())
                    cors1.append(cor)
                bbxs2 = []
                cors2 = []
                cor_lbl2 = []
                for idx, obj in lbl1_mov.items():
                    bbox = get_bbx_param([obj.h, obj.w, obj.l, obj.x, obj.y, obj.z, obj.ry], transforms1, 'radar')
                    bbxs2.append(bbox)
                    cor = np.asarray(bbox.get_box_points())
                    cors2.append(cor)
                    cor_lbl2.append(obj)
                fig = plt.figure()
                ax = fig.add_subplot()
                ax.scatter(pc1[:, 0], pc1[:, 1], s=5, c='grey', marker='.', edgecolors='none')
                ax.scatter(pc1_mov[:, 0], pc1_mov[:, 1], s=5, c='black', marker='.', edgecolors='none')

                cmap = get_cmap(len(objects))
                for i in range(len(objects)):
                    key = list(objects.keys())[i]
                    ax.scatter(objects[key].detach().cpu().numpy()[:, 0 + 3],
                               objects[key].detach().cpu().numpy()[:, 1 + 3], s=5, color=cmap(i), marker='.',
                               edgecolors='none')
                    centre = obj_centre(objects[key][:, :3, :])[0]
                    ax.text(centre[0], centre[1], str(key), alpha=0.7, size=8)
                # for i in range(len(cors1)):
                #     ax.scatter(cors1[i][:, 0], cors1[i][:, 1], s=10, c='black', marker='.', edgecolors='none')
                for cor in cors2:
                    cor = cor[[True, True, True, False, False, False, False, True], :]
                    x_values = [cor[0, 0], cor[1, 0]]
                    y_values = [cor[0, 1], cor[1, 1]]
                    plt.plot(x_values, y_values, 'bo-', linewidth=0.3, markersize=0)
                    x_values = [cor[0, 0], cor[2, 0]]
                    y_values = [cor[0, 1], cor[2, 1]]
                    plt.plot(x_values, y_values, 'bo-', linewidth=0.3, markersize=0)
                    x_values = [cor[1, 0], cor[3, 0]]
                    y_values = [cor[1, 1], cor[3, 1]]
                    plt.plot(x_values, y_values, 'bo-', linewidth=0.3, markersize=0)
                    x_values = [cor[2, 0], cor[3, 0]]
                    y_values = [cor[2, 1], cor[3, 1]]
                    plt.plot(x_values, y_values, 'bo-', linewidth=0.3, markersize=0)
                plt.xlim([-10, 50])
                plt.ylim([30, -30])
                plt.show()
                plt.axis('off')
                Path("./results_vis/").mkdir(parents=True, exist_ok=True)
                plt.savefig("./results_vis/seq{}.png".format(str(index)), dpi=200)
                plt.close()

        if mode == 'train':
            opt.zero_grad()
            loss.backward()
            opt.step()

        batch_size = 1
        total_loss += loss.item() * batch_size

        for l in loss_items:
            loss_items[l].append(items[l].detach().cpu().numpy())

    # --- (1.E) 在此处添加评估指标计算 ---
    cls_met = {}  # 初始化空的分类指标字典
    if mode == 'eval' and len(all_gt_labels) > 0:

        # 目标名称必须与 CLASS_MAP 的索引 0, 1, 2 对应
        target_names = ['Car', 'Pedestrian', 'Cyclist']

        # 使用 output_dict=True 来获取结构化报告
        report = classification_report(all_gt_labels, all_pred_labels,
                                       target_names=target_names, output_dict=True,
                                       zero_division=0)

        cls_met['accuracy'] = accuracy_score(all_gt_labels, all_pred_labels)

        # 提取关键指标，使其易于打印
        for class_name in target_names:
            if class_name in report:
                cls_met[f'{class_name}_f1-score'] = report[class_name]['f1-score']

        cls_met['macro_avg_f1'] = report['macro avg']['f1-score']

    return num_examples, total_loss, loss_items, trk_met, seg_met, flow_met, cls_met


def plot_loss_epoch(train_items_iter, args, epoch):
    plt.clf()
    plt.plot(np.array(train_items_iter['Loss']).T, 'b')
    plt.plot(np.array(train_items_iter['SceneFlowLoss']).T, 'r')
    plt.plot(np.array(train_items_iter['SegLoss']).T, 'g')
    plt.plot(np.array(train_items_iter['ClassificationLoss']).T, 'c')  # <-- (步骤 3.E) 添加这一行
    plt.legend(['Total', 'SceneFlowLoss', 'SegLoss', 'ClassificationLoss'], loc='upper right') # <-- (步骤 3.E) 更新图例
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.savefig('checkpoints/%s/loss_train_%s.png' % (args.exp_name, epoch), dpi=500)


def get_carterian_res(pc, sensor):
    ## measure resolution for r/theta/phi
    if sensor == 'radar':  # LRR30
        r_res = 0.2  # m
        theta_res = 1 * np.pi / 180  # radian
        phi_res = 1.6 * np.pi / 180  # radian

    if sensor == 'lidar':  # HDL-64E
        r_res = 0.04  # m
        theta_res = 0.4 * np.pi / 180  # radian
        phi_res = 0.08 * np.pi / 180  # radian

    res = np.array([r_res, theta_res, phi_res])
    ## x y z
    x = pc[:, 0]
    y = pc[:, 1]
    z = pc[:, 2]

    ## from xyz to r/theta/phi (range/elevation/azimuth)
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    theta = np.arcsin(z / r)
    phi = np.arctan2(y, x)

    ## compute xyz's gradient about r/theta/phi
    grad_x = np.stack((np.cos(phi) * np.cos(theta), -r * np.sin(theta) * np.cos(phi), -r * np.cos(theta) * np.sin(phi)),
                      axis=2)
    grad_y = np.stack((np.sin(phi) * np.cos(theta), -r * np.sin(phi) * np.sin(theta), r * np.cos(theta) * np.cos(phi)),
                      axis=2)
    grad_z = np.stack((np.sin(theta), r * np.cos(theta), np.zeros((np.size(x, 0), np.size(x, 1)))), axis=2)

    ## measure resolution for xyz (different positions have different resolution)
    x_res = np.sum(abs(grad_x) * res, axis=2)
    y_res = np.sum(abs(grad_y) * res, axis=2)
    z_res = np.sum(abs(grad_z) * res, axis=2)

    xyz_res = np.stack((x_res, y_res, z_res), axis=2)

    return xyz_res


def vis_temp(bbb, gt_mov_pts, i, pc1, pc1_wrap, pc2, thres_cls, objects_curr, objects, args):
    ############################################
    # for debug use
    if gt_mov_pts != None and i >= 0:
        mov_pts = pc1.permute(0, 2, 1)[:, :, thres_cls]
        fig = plt.figure()
        ax = fig.add_subplot()

        ax.scatter(pc2.detach().cpu().numpy()[0, :, 0], pc2.detach().cpu().numpy()[0, :, 2], s=1,
                   c='green', marker='.', edgecolors='none', label='pc2')
        ax.scatter(pc1.detach().cpu().numpy()[0, :, 0], pc1.detach().cpu().numpy()[0, :, 2], s=1,
                   c='blue', marker='.', edgecolors='none', label='pc1')
        for key, obj in objects.items():
            ax.scatter(obj[0, 0, :].detach().cpu().numpy(), obj[0, 2, :].detach().cpu().numpy(), marker='.', s=1,
                       c='red', edgecolors='none', label='pred_object_pt' + str(key))
            centre = obj_centre(obj[:, :3, :])[0]
            ax.text(centre[0], centre[2], str(key), alpha=0.7, size=8)

        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')
        ax.legend(loc=1, prop={'size': 4}, markerscale=5)

        plt.xlim([-20, 20])
        plt.ylim([0, 35])

        plt.show()
        plt.savefig('checkpoints/%s/models/' % args.exp_name + str(i) + ".png", dpi=500)
    ##########################################################################


def eval_scene_flow(pc, pred, labels, mask):
    mask = mask.squeeze(0)
    pc = pc.cpu().numpy()
    pred = pred.cpu().detach().numpy()
    labels = labels.cpu().numpy()
    mask = mask.detach().cpu().numpy()
    error = np.sqrt(np.sum((pred - labels) ** 2, 1) + 1e-20)
    epe = np.mean(error)
    gtflow_len = np.sqrt(np.sum(labels * labels, 1) + 1e-20)

    ## obtain x y z measure resolution for each point (radar lidar)
    xyz_res_r = get_carterian_res(pc, 'radar')
    res_r = np.sqrt(np.sum(xyz_res_r, 2) + 1e-20)
    xyz_res_l = get_carterian_res(pc, 'lidar')
    res_l = np.sqrt(np.sum(xyz_res_l, 2) + 1e-20)

    ## calcualte Resolution-Normalized Error
    rn_error = error / (res_r / res_l)
    rne = np.mean(rn_error)
    mov_rne = np.sum(rn_error[:, mask == 0]) / (np.sum(mask == 0) + 1e-6)
    stat_rne = np.mean(rn_error[:, mask == 1])
    avg_rne = (mov_rne + stat_rne) / 2

    ## calculate Strict/Relaxed Accuracy Score
    sas = np.sum(np.logical_or((rn_error <= 0.10), (rn_error / gtflow_len <= 0.10))) / (
            np.size(pred, 0) * np.size(pred, 2))
    ras = np.sum(np.logical_or((rn_error <= 0.20), (rn_error / gtflow_len <= 0.20))) / (
            np.size(pred, 0) * np.size(pred, 2))

    sf_metric = {'rne': rne, '50-50 rne': avg_rne, 'mov_rne': mov_rne, 'stat_rne': stat_rne, \
                 'sas': sas, 'ras': ras, 'epe': epe}

    return sf_metric


def eval_motion_seg(pre, gt):
    pre = pre.cpu().detach().numpy()
    gt = gt.cpu().detach().numpy()
    tp = np.logical_and((pre == 1), (gt == 1)).sum() + 1e-20
    tn = np.logical_and((pre == 0), (gt == 0)).sum() + 1e-20
    fp = np.logical_and((pre == 1), (gt == 0)).sum() + 1e-20
    fn = np.logical_and((pre == 0), (gt == 1)).sum() + 1e-20
    acc = (tp + tn) / (tp + tn + fp + fn)
    sen = tp / (tp + fn)
    miou = 0.5 * (tp / (tp + fp + fn + 1e-4) + tn / (tn + fp + fn + 1e-4))
    seg_metric = {'acc': acc, 'miou': miou, 'sen': sen}

    return seg_metric


def get_cmap(n, name='hsv'):
    '''Returns a function that maps each index in 0, 1, ..., n-1 to a distinct 
    RGB color; the keyword argument name must be a standard mpl colormap name.'''
    return plt.cm.get_cmap(name, n)

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False