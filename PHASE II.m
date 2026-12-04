
%% ============================================================
%% CROSS-CONFIGURATION TRANSFER LEARNING FOR THERMOGRAM RUL CNN
%% Advanced ML Scientist & xAI Transfer Learning Architect
%% ============================================================

%% ------------------ REPRODUCIBILITY -------------------------
rng(42,'twister');

%% ------------------ USER CONFIGURATION ----------------------
imageFolder   = './Thermograms/';
metadataFile  = './metadata.xlsx';

configurations = ["1-row","2-row","4-row"];
numConfigs = 3;


backboneName = 'vgg16';
numLoadLevels = 13;
numImagesPerLevel = 10;

metaDropProb = 1;

%% ------------------ BACKBONE SETUP ---------------------------
switch backboneName
    case 'vgg16'
        inputImageSize = [224 224 3];
        featureLayerName = 'fc7';
        visualLayer = 'conv5_3';
        removeLayerNames = {'relu7','drop7','fc8','prob','output'};
    otherwise
        error('Only VGG16 fully supported in this transfer script.');
end

%% ------------------ LOAD METADATA ----------------------------
tbl = metadata_embedded();

newTbl = table('Size',[0,8], ...
    'VariableTypes',{'string','string','cell','string','double','double','double','double'}, ...
    'VariableNames',{'SpecimenID','Configuration','ConfigVec','ImagePath', ...
                     'LoadLevel','CyclesSoFar','LifeFraction','Damage'});

for i = 1:height(tbl)
    specID = string(tbl.SpecimenID{i});
    config = string(tbl.Configuration{i});

    cfgIdx = find(configurations == config);
    if isempty(cfgIdx); continue; end
cfgVec = zeros(1, numConfigs);

if config == "1-row"
    cfgVec(1) = 1;
elseif config == "2-row"
    cfgVec(2) = 1;
elseif config == "4-row"
    cfgVec(3) = 1;
else
    continue;
end


    totalCycles = double(tbl.TotalCyclesToFailure(i));
    if isnan(totalCycles); continue; end

    cumCycles = 0;

    for j = 1:numLoadLevels
        loadCol   = sprintf('LoadLevel%d',j);
        cyclesCol = sprintf('CyclesApplied%d',j);
        damageCol = sprintf('Damage%d',j);

        loadLevel = safeScalar(tbl{i, loadCol});
        %if isnan(loadLevel); continue; end

        cyclesLvl = NaN;
        if ismember(cyclesCol,tbl.Properties.VariableNames)
            cyclesLvl = safeScalar(tbl{i, cyclesCol});
        end

        damageVal = NaN;
        if ismember(damageCol, tbl.Properties.VariableNames)
            damageVal = safeScalar(tbl{i, damageCol});
        end

        remCycles = max(totalCycles - cumCycles,0);
        lifeFrac  = remCycles / totalCycles;

        for k = 1:numImagesPerLevel
            imgCol = sprintf('ImagePath%d_%d',j,k);
            if ~ismember(imgCol,tbl.Properties.VariableNames); continue; end
            imgName = tbl{i,imgCol};
            if iscell(imgName); imgName=imgName{1}; end
            if ismissing(imgName); continue; end

            imgPath = fullfile(imageFolder,config,specID,char(imgName));
            if ~isfile(imgPath); continue; end

            cumCycles = double(cumCycles);
            remCycles = double(remCycles);

            row = table(specID, config, {cfgVec}, string(imgPath), ...
                double(loadLevel), double(cumCycles), double(lifeFrac), double(damageVal), ...
                'VariableNames', newTbl.Properties.VariableNames);

            newTbl = [newTbl; row];
        end

        if ~isnan(cyclesLvl)
            cumCycles = cumCycles + cyclesLvl;
        end
    end
end

%% ------------------ TRAIN / VAL SPLIT ------------------------
trainSpecs = [
    "1row_Spec1","1row_Spec2","1row_Spec4","1row_Spec5", ...
    "2row_Spec1","2row_Spec3","2row_Spec4","2row_Spec5", ...
    "4row_Spec1","4row_Spec2","4row_Spec3","4row_Spec4"];
valSpecs   = ["2row_BVID","4row_BVID"];

trainMask = ismember(newTbl.SpecimenID,trainSpecs);
valMask   = ismember(newTbl.SpecimenID,valSpecs);

trainData = newTbl(trainMask,:);
valData   = newTbl(valMask,:);

%% ------------------ NORMALIZATION ----------------------------
muLoad = mean(trainData.LoadLevel,'omitnan'); sdLoad = std(trainData.LoadLevel,'omitnan'); if sdLoad==0, sdLoad=1; end
muCycles = mean(trainData.CyclesSoFar,'omitnan'); sdCycles = std(trainData.CyclesSoFar,'omitnan'); if sdCycles==0, sdCycles=1; end
muDamage = mean(trainData.Damage,'omitnan'); sdDamage = std(trainData.Damage,'omitnan'); if sdDamage==0, sdDamage=1; end

metaCols = {'LoadLevel','CyclesSoFar','Damage'};
for c = 1:numel(metaCols)
    idx = isnan(newTbl.(metaCols{c}));
    newTbl.(metaCols{c})(idx) = 0;
end
% Apply normalization (MATCHES 1-row training)
newTbl.LoadLevel   = (newTbl.LoadLevel   - muLoad)   ./ sdLoad;
newTbl.CyclesSoFar = (newTbl.CyclesSoFar - muCycles) ./ sdCycles;
newTbl.Damage     = (newTbl.Damage     - muDamage) ./ sdDamage;

trainData = newTbl(trainMask,:);
valData   = newTbl(valMask,:);

%% ------------------ DATASTORES (IMAGES + METADATA) -------------
trainImgDS = imageDatastore(trainData.ImagePath, ...
    'ReadFcn',@(x) preprocessImage(x,inputImageSize));
valImgDS   = imageDatastore(valData.ImagePath, ...
    'ReadFcn',@(x) preprocessImage(x,inputImageSize));

trainConfigMat = zeros(height(trainData), numConfigs);
for i = 1:height(trainData)
    trainConfigMat(i,:) = trainData.ConfigVec{i};
end
valConfigMat = zeros(height(valData), numConfigs);
for i = 1:height(valData)
    valConfigMat(i,:) = valData.ConfigVec{i};
end

trainTabArray = [trainData.LoadLevel, trainData.CyclesSoFar, trainData.Damage, trainConfigMat];
valTabArray   = [valData.LoadLevel, valData.CyclesSoFar, valData.Damage, valConfigMat];

trainTabDS = arrayDatastore(trainTabArray);
valTabDS   = arrayDatastore(valTabArray);

trainDS = combine(trainImgDS, trainTabDS, arrayDatastore(trainData.LifeFraction));
valDS   = combine(valImgDS,   valTabDS,   arrayDatastore(valData.LifeFraction));

trainDS = transform(trainDS, @(d) formatForNetwork_withParams(d,numConfigs,true,metaDropProb));
valDS   = transform(valDS,   @(d) formatForNetwork_withParams(d,numConfigs,false,0));

%% ------------------ LOAD PRETRAINED SOURCE NET ----------------
load('trainedNet_mixedSource.mat','net');   % MUST EXIST
lgraph = layerGraph(net);

% --- Replace regression head ---
newFC = fullyConnectedLayer(1, 'Name', 'output', 'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10);
lgraph = replaceLayer(lgraph, 'output', newFC);

newReg = regressionLayer('Name','regression_output');
lgraph = replaceLayer(lgraph, 'regression_output', newReg);

%% ------------------ FREEZE INVARIANT LAYERS ------------------
freezeNames = ["conv1_1","conv1_2","conv2_1","conv2_2","conv3_1","conv3_2","conv3_3","conv4_1","conv4_2","conv4_3","conv5_1"];
for i = 1:numel(freezeNames)
    L = lgraph.Layers(strcmp({lgraph.Layers.Name},freezeNames(i)));
    if isempty(L); continue; end
    L.WeightLearnRateFactor = 0;
    L.BiasLearnRateFactor = 0;
    lgraph = replaceLayer(lgraph,L.Name,L);
end

%% ------------------ TRAIN (TRANSFER) -------------------------
options = trainingOptions('adam', ...
    'InitialLearnRate',3e-4, ...
    'MaxEpochs',35, ...
    'MiniBatchSize',32, ...
    'Shuffle','every-epoch', ...
    'Verbose',false, ...
    'Plots','training-progress');

[netTransfer,info] = trainNetwork(trainDS,lgraph,options);
save('trainedNet_alltoBVID.mat','netTransfer');

%% === IMAGE-ONLY TRANSFER EVALUATION (SEPARATED BY SPECIMEN TYPE) ===
valSpecimens = unique(valData.SpecimenID);
% These are no longer required because valData contains only:
% 2row_BVID and 4row_BVID
% isBVID = contains(valSpecimens,"BVID");
% isSN = contains(valSpecimens,"SN");
markers = {'o','s','d','^','v','>','<','p','h','+','x',''};
valSpecimens = unique(valData.SpecimenID);
figure('Color','w');
hold on;
grid on;
colors = lines(numel(valSpecimens));
markers = {'o','s','d','^','v','>','<','p','h','+','x',''};
% ADD THESE TWO LINES BEFORE THE LOOP
allTrueVals = [];
allPredVals = [];
for i = 1:numel(valSpecimens)
specID = valSpecimens(i);
specMask = valData.SpecimenID == specID;
testSubset = valData(specMask,:);
[trueVals,predVals] = runImageOnlyEval( ...
netTransfer,testSubset,inputImageSize,numConfigs);
% ADD THESE TWO LINES IMMEDIATELY AFTER runImageOnlyEval
allTrueVals = [allTrueVals; trueVals(:)];
allPredVals = [allPredVals; predVals(:)];
% RMSE for the individual specimen
rmse = sqrt(mean((trueVals-predVals).^2));
markerShape = markers{mod(i-1,numel(markers))+1};
scatter(trueVals,predVals,70, ...
'Marker',markerShape, ...
'MarkerEdgeColor',colors(i,:), ...
'LineWidth',1.5, ...
'DisplayName',specID + ...
" | RMSE=" + num2str(rmse,3));
end
% ADD THESE LINES AFTER THE LOOP
% These calculate the combined results for both specimens
errors = allPredVals-allTrueVals;
overallMAE = mean(abs(errors));
overallRMSE = sqrt(mean(errors.^2));
fprintf('');
fprintf('OVERALL IMAGE-ONLY BVID EXTERNAL VALIDATION');
fprintf('Specimens = 2row_BVID and 4row_BVID');
fprintf('Number of thermograms = %d',numel(allTrueVals));
fprintf('Overall MAE = %.6f',overallMAE);
fprintf('Overall RMSE = %.6f',overallRMSE);
plot([0 1],[0 1],'k--','LineWidth',2, ...
'DisplayName','Ideal Prediction');
xlabel('True Life Fraction');
ylabel('Predicted Life Fraction');
title(sprintf(['Image-only External Validation: BVID Specimens' ...
'Overall MAE = %.3f, RMSE = %.3f'], ...
overallMAE,overallRMSE));
legend('Location','best');
axis([0 1 0 1]);
axis square;
set(gca,'FontSize',13,'LineWidth',1.5);
%% ============================================================
%% ============================================================
%% ============================================================
%% ---------------------- SN SPECIMEN -------------------------
%% (2row_SN – CAF Loading, Non-Failure Case)
%% ============================================================

% snSpecs = valSpecimens(isSN);
% 
% figure('Color','w');
% hold on;
% grid on;
% 
% colors = lines(numel(snSpecs));
% 
% for i = 1:numel(snSpecs)

    % specID = snSpecs(i);
    % 
    % specMask = valData.SpecimenID == specID;
    % testSubset = valData(specMask,:);
    % 
    % % ---- Run prediction ----
    % [trueVals, predVals] = runImageOnlyEval( ...
    %     netTransfer, testSubset, inputImageSize, numConfigs);

  % =========================================================
% Recover CAF loading progression from metadata
% =========================================================

% idxSpec = strcmp(string(tbl.SpecimenID), specID);
% 
% cycles1 = safeScalar(tbl.CyclesApplied1(idxSpec));
% cycles2 = safeScalar(tbl.CyclesApplied2(idxSpec));
% cycles3 = safeScalar(tbl.CyclesApplied3(idxSpec));
% 
% % ---- cumulative fatigue progression ----
% cumCycles = [
%     cycles1;
%     cycles1 + cycles2;
%     cycles1 + cycles2 + cycles3
% ];
% 
% % ---- normalize by total CAF history ----
% appliedFrac = cumCycles ./ 1e6;
% 
% 
% % =========================================================
% % Assign each thermogram to CAF loading state
% %
% % 3 images  -> 0.005
% % 3 images  -> 0.505
% % 4 images  -> 1.0
% % =========================================================
% 
% xVals = [
%     repmat(appliedFrac(1),3,1);
%     repmat(appliedFrac(2),3,1);
%     repmat(appliedFrac(3),4,1)
% ];
% 
% predVals = predVals(:);
%     % ---- Plot ----
%     plot(xVals, predVals, 'o-', ...
%         'Color', colors(i,:), ...
%         'LineWidth', 2, ...
%         'MarkerSize', 8, ...
%         'DisplayName', specID);
% 
%     % ---- Invariance metrics ----
% stdPred = std(predVals);
% drift = max(predVals) - min(predVals);
% 
%     fprintf('\nSN Specimen: %s\n', specID);
%     fprintf('Prediction Std   = %.4f\n', stdPred);
%     fprintf('Prediction Drift = %.4f\n', drift);
% 
% end
% 
% xlabel('Normalized Applied Fatigue Life');
% ylabel('Predicted Life Fraction');
% 
% title('SN Specimen – Prediction Stability Under CAF Loading');
% 
% legend('Location','best');
% 
% axis([0 1 0 1]);
% axis square;
% 
% set(gca,'FontSize',13,'LineWidth',1.5);

%% ================= Helper Functions ==========================
function imgOut = preprocessImage(imgPath, inputSize)

    % ---------------------- Handle missing files ----------------------
    if isempty(imgPath) || ~isfile(imgPath)
        imgOut = zeros([inputSize(1:2), 3], 'single');
        return;
    end

    % ------------------------- Read image ----------------------------
    img = imread(imgPath);

    % Ensure 3 channels
    if size(img,3) == 1
        img = repmat(img,[1 1 3]);
    elseif size(img,3) == 4
        img = img(:,:,1:3);
    end

    % Convert to floating point [0,1]
    img = im2single(img);

    % ------------------ Camera-invariant brightness -----------------
    % Convert to HSV
    hsvImg = rgb2hsv(img);

    % Normalize Value channel per image
    v = hsvImg(:,:,3);
    v = (v - mean(v(:))) / (std(v(:)) + 1e-8); % center & scale
    v = rescale(v);  % map back to [0,1]
    hsvImg(:,:,3) = v;

    % Convert back to RGB
    img = hsv2rgb(hsvImg);

    % ------------------ Mild smoothing to reduce camera noise --------
    img = imgaussfilt(img, 0.8);

    % ------------------ Resize to CNN input --------------------------
% ------------------ Resize to CNN input --------------------------
targetSize = inputSize(1:2);

scale = min(targetSize ./ size(img,[1 2]));
newSize = round(size(img,[1 2]) * scale);

img = imresize(img,newSize,'bilinear');   % <-- replace here

pad = targetSize - newSize;
img = padarray(img,floor(pad/2),0,'pre');
img = padarray(img,ceil(pad/2),0,'post');

    % ------------------ Clip for numerical stability -----------------
    img = max(min(img, 1), 0);

    imgOut = img;

end

function out = formatForNetwork_withParams(d,~,isTrain,p)
    tabVec = d{2};
    tabVec = tabVec(:)';  
    if isTrain && rand<p
        tabVec(:) = 0;
    end
    y = d{3};
    if iscell(y); y = y{1}; end
    y = y(:);
    y = y(1);
    y = single(y);
    tab = reshape(single(tabVec), [1 1 numel(tabVec)]);
    out = {d{1}, tab, y};
end

function v = safeScalar(x)
    if iscell(x); x = x{1}; end
    if isstring(x) && numel(x) == 1; x = char(x); end
    if any(isempty(x)) || any(ismissing(x)) || ~isscalar(x); v = NaN; else v = double(x); end
end
function [trueFrac, predFrac] = runImageOnlyEval(net, testData, inputImageSize, numConfigs)

    % -------- IMAGE DATASTORE --------
    imgDS = imageDatastore(testData.ImagePath, ...
        'ReadFcn', @(x) preprocessImage(x, inputImageSize));

    % -------- STRICT ZERO METADATA --------
    tabularSize = 3 + numConfigs;   % = 6 in your case
    zeroMeta = zeros(height(testData), tabularSize, 'single');
    tabDS = arrayDatastore(zeroMeta);

    % -------- COMBINE --------
    ds = combine(imgDS, tabDS);

    % Format EXACTLY like training
    ds = transform(ds, @(data) { ...
        data{1}, ...
        reshape(single(data{2}), [1 1 tabularSize]) });

    % -------- PREDICT --------
    predNorm = predict(net, ds);

    trueNorm = testData.LifeFraction;

    % Clip to [0,1]
    predFrac = max(min(predNorm(:),1),0);
    trueFrac = max(min(trueNorm(:),1),0);
end

