function result = run_feature2tree_pipeline(X, y, featureNames, varargin)
% Pipeline:
% 1) OOB based importance → 8 candidate features
% 2) K-fold CV permutation importance → top 5 stable features
% 3) single decesion tree using the top 5 features 


p = inputParser;
addParameter(p,'K',10);
addParameter(p,'NTREES',100);
addParameter(p,'R',30);             % permutation 
addParameter(p,'TOPK_CAND',8);      % default = 8 features
addParameter(p,'TOP_FINAL',5);
addParameter(p,'SEED',1000);
addParameter(p,'MinLeafSize',round(size(X,1)/50)); % limit tree complexity 
addParameter(p,'MaxNumSplits',8);   % limit tree complexity
parse(p,varargin{:});
K            = p.Results.K;
NTREES       = p.Results.NTREES;
R            = p.Results.R;
TOPK_CAND    = p.Results.TOPK_CAND;
TOP_FINAL    = p.Results.TOP_FINAL;
SEED         = p.Results.SEED;
MinLeafSize  = p.Results.MinLeafSize;
MaxNumSplits = p.Results.MaxNumSplits;

if ~iscategorical(y), y = categorical(y); end
if nargin < 3 || isempty(featureNames)
    featureNames = arrayfun(@(j) sprintf('f%d', j), 1:size(X,2), 'UniformOutput', false);
end

rng(SEED,'twister');

%% 1) OOB based importance
[oobTbl, candIdx] = oob_top_candidates(X, y, featureNames, TOPK_CAND, NTREES, SEED);

%% 2) CV permutation importance 
permOpt = struct('K',K, 'NTREES',NTREES, 'R',R, 'SEED',SEED);
cvOut = cv_perm_importance_candidates(X, y, featureNames, candIdx, permOpt);

% Stability criteria: consider both the frequency (how often it appears in the top-5 of each fold) and the average rank
freq   = cvOut.Top5Frequency;        % [numCand x 1]
meanRk = cvOut.MeanRank;             
meanDA = cvOut.MeanDeltaAUC;

% Priority: (1) frequency in descending order → (2) average rank in ascending order → (3) mean ΔAUC in descending order
[~, ord] = sortrows([ -freq,  meanRk, -meanDA ]);
finalIdx = candIdx(ord(1:min(TOP_FINAL, numel(candIdx))));

finalNames = featureNames(finalIdx);
disp(finalNames)
%% 3) single decision tree + visualization
tree = fitctree(X(:,finalIdx), y, ...
    'MinLeafSize', MinLeafSize, ...
    'MaxNumSplits', MaxNumSplits, ...
    'PredictorNames', finalNames, ...
    'Surrogate','off');
try
    cvtree = crossval(tree,'KFold',K);
    L = kfoldLoss(cvtree,'SubTrees','all');
    [~, bestIdx] = min(L);
    bestLevel = bestIdx - 1;
    tree = prune(tree,'Level',bestLevel);
catch
    % warning('Automatic pruning skipped: the current version does not support the SubTrees option. Only complexity control via MaxNumSplits or MinLeafSize is applied.');
end
% visualization
view(tree,'Mode','graph'); title('Single Decision Tree (Top-5 stable features)');

%% result packaging
result = struct();
result.OOBImportanceTable   = oobTbl;
result.CandidateIdx         = candIdx;
result.CVPermutationOutput  = cvOut;
result.FinalTop5Idx         = finalIdx;
result.FinalTop5Names       = finalNames;
result.Tree                 = tree;

disp('===== Final Top-5 (stable) =====');
disp(result.FinalTop5Names(:));
end