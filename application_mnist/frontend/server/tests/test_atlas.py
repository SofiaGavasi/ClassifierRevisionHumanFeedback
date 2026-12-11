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


def test_concept_evidence_distinct_footprints():
    from application_mnist.frontend.server.atlas import concept_evidence
    import numpy as np
    definitions = [{'index': 0, 'cells': [[0, True], [1, False]]},
                   {'index': 1, 'cells': [[1, True], [2, True]]}]
    X = np.array([[0, 0], [1, 1]])
    y = np.array([0, 1])
    terms = [((0, True), (1, False)), ((1, False), (0, True)), ((0, False),)]
    result = concept_evidence(definitions, X, y, 2, terms, 1)
    assert result['discoveredUniqueSourceReasons'] == 2
    assert result['maps']['all'] == [1, 1, .5, 0]
    assert result['maps']['active'] == [.5, .5, 0, 0]
    assert result['maps']['inactive'] == [.5, 1, .5, 0]
    empty = concept_evidence(definitions, X, y, 2, [], 0)
    assert empty['reasons'] == [] and empty['maps']['all'] == [0]*4
