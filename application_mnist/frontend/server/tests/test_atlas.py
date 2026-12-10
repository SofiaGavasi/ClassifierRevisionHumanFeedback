import numpy as np
from application_mnist.frontend.server.atlas import build_atlas

def test_aggregated_class_and_reason_maps_are_not_conflated():
    X=np.array([[1,0,1,0],[1,1,0,0],[0,0,0,1],[0,1,0,1]],dtype=np.uint8)
    y=np.array([1,1,0,0],dtype=np.uint8)
    sources=[((0,True),(1,False)),((0,True),(2,True)),((0,True),(1,False))]
    candidates=[{'index':0,'removed':((1,False),)}, {'index':1,'removed':((1,False),)}, {'index':2,'removed':((2,True),)}]
    atlas=build_atlas(X,y,1,X[1],candidates,sources,grid=2,clean_train=X.copy(),complete=False)
    assert atlas['targetImageCount']==2
    assert atlas['discoveredUniqueSourceReasons']==2
    assert atlas['empiricalTargetInk'][0]==1.0
    assert atlas['sourcePIRequiresInk'][0]==1.0
    assert atlas['sourcePIRequiresBlank'][1]==0.5
    assert atlas['clusters'][0]['candidateIndices']==[0,1]
    assert atlas['candidateEvidence'][0]['blockingCells'][0]['sourceRequirementFrequency']==0.5
    assert atlas['cleanTargetInk']==atlas['empiricalTargetInk']
    assert not atlas['completeForSelectedFeedback']
