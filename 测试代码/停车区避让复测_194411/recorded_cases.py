"""将原图所测的世界坐标占用接入分段闭环。终点时间策略单独见 test_finish_guard。"""
from dynamic_cases import HERE, RUN, SITES, HZ, simulate, json


def main():
    snapshots = json.loads((HERE/'tracks_after.json').read_text(encoding='utf8'))
    rows = []
    for site in SITES:
        for lag in (1, 2, 3):
            r = simulate(site, ('相机估计', 1., 0., lag, 0.), snapshots=snapshots)
            rows.append(r)
            print(site, lag, r['gap_m'], r['static_gap_m'], r['last_3s_m'], r['reason'])
    report = dict(run=RUN.name, hz=HZ, cases=rows,
                  assumptions=['改向后沿用原视角各车的世界坐标估计，不能复原新视角的检出与遮挡。',
                               '保留相机位置误差、轨迹切换和其他已见车辆，时间以相机最新已到观测为准。',
                               '净空以各段主要银车的平滑重建和六辆停放车为参照，无法替代平台碰撞回显。',
                               '持续至估计接触后 14 秒。倒计时和原始照片识别、正式提交另行测试。'])
    (HERE/'recorded_results.json').write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1), encoding='utf8')


if __name__ == '__main__':
    main()
