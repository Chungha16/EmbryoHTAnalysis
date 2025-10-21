function out = cv_perm_importance_candidates(X, y, featureNames, candIdx, opt)
% Compute K-fold permutation ΔAUC restricted to candIdx
K      = opt.K; 
NTREES = opt.NTREES; 
R      = opt.R; 
SEED   = opt.SEED;

if ~iscategorical(y), y = categorical(y); end
rng(SEED,'twister');

cvp = cvpartition(y,'KFold',K,'Stratify',true);
cls = categories(y); posClass = cls{end};

numCand = numel(candIdx);
dAUC = nan(K, numCand);
rankPerFold = nan(K, numCand);

for f = 1:K
    tr = training(cvp,f); te = test(cvp,f);
    Xtr = X(tr,:); ytr = y(tr);
    Xte = X(te,:); yte = y(te);

    % RF training
    rf = TreeBagger(NTREES, Xtr, ytr, 'Method','classification');

    % base AUC
    [~, scr] = predict(rf, Xte);
    [~, posIdx] = ismember(posClass, rf.ClassNames);
    baseProb = scr(:, posIdx);
    [~,~,~, baseAUC] = perfcurve(yte, baseProb, posClass);

    % Permute only the candidate features
    for c = 1:numCand
        j = candIdx(c);
        drops = zeros(R,1);
        for r = 1:R
            % Stronger reproducibility: fixed seed per fold/feature/repeat
            rng(SEED*1e6 + f*1e3 + j*10 + r, 'twister');

            Xperm = Xte;
            Xperm(:,j) = Xperm(randperm(size(Xperm,1)), j);
            [~, scr_p] = predict(rf, Xperm);
            permProb   = scr_p(:, posIdx);
            [~,~,~, auc_p] = perfcurve(yte, permProb, posClass);
            drops(r) = baseAUC - auc_p;
        end
        dAUC(f,c) = mean(drops);
    end

    % Within-fold ranking (descending importance: larger ΔAUC = more important)
    [~, rk] = sort(dAUC(f,:), 'descend');
    invRank = zeros(1,numCand);
    invRank(rk) = 1:numCand;
    rankPerFold(f,:) = invRank;
end

% Summaries: mean / confidence interval, etc.
MeanDeltaAUC = mean(dAUC,1)';
SE = std(dAUC,0,1)'/sqrt(K);
CI95 = 1.96*SE;

% Stability: frequency of appearing in the top-5 within each fold
TopN = 5;
Top5Frequency = sum(rankPerFold <= TopN, 1)';

% Average rank
MeanRank = mean(rankPerFold,1)';

% Compile into a table
tbl = table(featureNames(candIdx)', MeanDeltaAUC, CI95, MeanRank, Top5Frequency, ...
    'VariableNames', {'Feature','MeanDeltaAUC','CI95','MeanRank','Top5Frequency'});
tbl = sortrows(tbl, {'Top5Frequency','MeanRank','MeanDeltaAUC'}, {'descend','ascend','descend'});

out = struct();
out.Table          = tbl;
out.MeanDeltaAUC   = MeanDeltaAUC;
out.CI95           = CI95;
out.MeanRank       = MeanRank;
out.Top5Frequency  = Top5Frequency;
out.FoldDeltaAUC   = dAUC;
out.FoldRanks      = rankPerFold;

disp('=== CV Permutation (candidates) Summary ===');
disp(tbl);
end