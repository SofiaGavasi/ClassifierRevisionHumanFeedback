import numpy as np

from application_mnist.experiments.rule_failure import apply_marker, shortcut_data, unseen_digits_data


def fake_mnist(seed=5):
    rng=np.random.default_rng(seed)
    raw={}
    for split,count in [('train',30),('test',10)]:
        y=np.repeat(np.arange(10,dtype=np.uint8),count)
        images=rng.integers(0,30,size=(len(y),28,28),dtype=np.uint8)
        for i,d in enumerate(y):
            images[i,5:20,5+int(d)%12:7+int(d)%12]=220
            images[i,10:12,7:18]=int(d)*20
        raw[f'{split}_images']=images
        raw[f'{split}_labels']=y
    return raw


def test_unseen_digits_disjoint_train_val_and_test_sources():
    raw=fake_mnist()
    data=unseen_digits_data(raw,train_digits=(0,1,2,3),grid=7,train_limit=100,val_limit=100,test_limit=60)
    assert set(map(int,data['train_digit_labels']))=={0,1,2,3}
    assert set(map(int,data['val_digit_labels']))=={4,5,6,7,8,9}
    assert set(map(int,data['test_digit_labels']))=={4,5,6,7,8,9}
    assert not set(data['train_source_indices'])&set(data['val_source_indices'])
    assert data['train_features'].shape[1]==49
    assert np.array_equal(data['train_labels'],data['train_digit_labels']%2)


def test_shortcut_marker_visible_and_exactly_encoded():
    raw=fake_mnist()
    data=shortcut_data(raw,grid=7,train_limit=100,test_limit=40,
                       train_correlation=1.0,evaluation_correlation=0.0,seed=10)
    for split in ('train','val','test'):
        y=data[f'{split}_labels']; X=data[f'{split}_features']; imgs=data[f'{split}_images']
        desired = y if split=='train' else 1-y
        assert np.array_equal(X[:,0],desired)
        assert np.array_equal(imgs[:,0,0],desired*255)
        assert np.array_equal(data[f'{split}_clean_images'],raw[f'{"train" if split!="test" else "test"}_images'][data[f'{split}_source_indices']])
    assert not set(data['train_source_indices'])&set(data['val_source_indices'])


def test_marker_does_not_mutate_source():
    raw=fake_mnist()
    images=raw['test_images'].copy()
    out, marker=apply_marker(images,np.zeros(len(images),dtype=np.uint8),7,1.0,10)
    assert np.array_equal(raw['test_images'],images)
    assert np.all(marker==0)
    assert np.all(out[:,:4,:4]==0)
