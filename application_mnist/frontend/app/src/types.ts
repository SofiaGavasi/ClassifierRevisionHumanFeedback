export type Literal = { index: number; row: number; col: number; requiresInk: boolean };
export type Candidate = { index: number; source_count: number; source: Literal[]; kept: Literal[]; removed: Literal[] };
export type RunList = { runs: string[]; location: string };
export type Model = { id: string; task: string; grid: number; tree: string; valAccuracy: number; feedbackCount: number; scenario?: string | null; description?: string };
export type Mistake = { index: number; candidateCount: number; complete: boolean; distance: number; actual: number; predicted: number };
export type Example = {
  modelId: string; index: number; split: string; grid: number; threshold: number;
  pixels: number[]; features: number[]; predicted: string; desired: string;
  desiredBinary: number; distance: number; complete: boolean; scenario?: string | null; scenarioDetails?: {description?:string;warning?:string;train_digits?:number[];unseen_digits?:number[]}; candidates: Candidate[];
};
export type RealSample = { pixels: number[]; features: number[] };
export type Family = {
  candidateIndex: number; realOriginal: RealSample[]; realNewlyAllowed: RealSample[];
  realOriginalCount: number; realNewlyAllowedCount: number;
  syntheticOriginal: number[][]; syntheticRelaxed: number[][];
  counterfactual: number[]; feedbackFeatures: number[]; removed: Literal[]; note: string;
};

export type AtlasCluster = { cells: { index:number; row:number; col:number; sourceRequiresInk:boolean }[]; candidateIndices:number[]; count:number };
export type Atlas = { grid:number; targetLabel:number; targetImageCount:number; otherImageCount:number; discoveredUniqueSourceReasons:number;
  completeForSelectedFeedback:boolean; empiricalTargetInk:number[]; empiricalOtherInk:number[]; cleanTargetInk:number[]|null;
  sourcePIRequiresInk:number[]; sourcePIRequiresBlank:number[]; sourcePITension:number[];
  clusters:AtlasCluster[]; candidateEvidence:{candidateIndex:number; meanSourceUnusualness:number; blockingCells:{index:number;row:number;col:number;sourceRequiresInk:boolean;sourceRequirementFrequency:number;feedbackValueFrequency:number;unusualRequirement:number}[]}[]; caveat:string };
