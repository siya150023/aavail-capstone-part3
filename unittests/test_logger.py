import logger


def test_train_log_has_header_and_row(sandbox):
    logger.update_train_log("t", "{}", 1.5, "0.1", "note", test=True)
    df = logger.read_logs('train', test=True)
    assert list(df.columns) == logger.TRAIN_COLUMNS and len(df) == 1


def test_predict_log_appends(sandbox):
    for i in range(3):
        logger.update_predict_log("all", "2019-01-01", 1.0 * i, "{}", False, 0.01, "0.1", test=True)
    assert len(logger.read_logs('predict', test=True)) == 3


def test_read_logs_empty(sandbox):
    assert logger.read_logs('predict').empty


def test_list_logs(sandbox):
    logger.update_predict_log("all", "2019-01-01", 1.0, "{}", False, 0.01, "0.1", test=True)
    assert logger.list_logs() == ['predict-test.log']
