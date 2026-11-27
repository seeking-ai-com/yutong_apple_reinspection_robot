
context_menu_part_1 = [
        {
            'label': "启动所有检测软件",      # 中文显示
            'func': "startAllApp",           # 单击传回的标识
        },
        {
            'label': "关闭所有检测软件",
            'func': "closeAllApp",
        },
        {
            'label': "重启所有检测软件",
            'func': "restartAllApp",
        },
        { 'type': "sep" }]

context_menu_part_2 = [{ 'type': "sep" },
        {
            'label': "启动所有IPU",
            'func': "startAllIpu",
        },
        {
            'label': "关闭所有IPU",
            'func': "closeAllIpu",
        },
        {
            'label': "重启所有IPU",
            'func': "restartAllIpu",
        },
        { 'type': "sep" },
        {
            'label': "关闭所有的计算机",
            'func': "closeAllPc",
            'warning': '确认是否关闭所有计算机？'
        },
        {
            'label': "重启所有的计算机",
            'func': "restartAllPc",
            'warning': '确认是否重启所有计算机？'
        },
    ]