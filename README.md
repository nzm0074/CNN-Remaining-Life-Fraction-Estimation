# CNN-Remaining-Life-Fraction-Estimation
Convolutional Neural Network for life estimation under fatigue loading

Thermogram CNN User Manual
Use the two MATLAB scripts to estimate the remaining life fraction (RLF) defined by the fatigue test. Train the source model in Phase I, then fine-tune that checkpoint with image inputs and masked metadata in Phase II.
1. Put the thermograms in the project folder
Save the script with metaDropProb = 0.4 as PhaseI_Train.m and the script with metaDropProb = 1 as PhaseII_FineTune.m. Open that folder in MATLAB as the Current Folder. Use Deep Learning Toolbox, the pretrained VGG-16 support package, and Image Processing Toolbox.
In both scripts, imageFolder defaults to ./Thermograms/. Put the RGB thermograms in configuration and specimen folders, as in these examples:
Thermograms/1-row/1row_Spec1/frame001.png
Thermograms/2-row/2row_BVID/frame001.png
Thermograms/4-row/4row_BVID/frame001.png
Each script reads up to numImagesPerLevel = 10 preselected thermograms per load block. 
2. Name the configurations and enter the metadata
Use 1-row, 2-row, and 4-row in the folder names, the metadata table, and configurations. Keep the same order in both phases because Phase II uses a fixed configuration encoding.
Both scripts call metadata_embedded(). Put metadata_embedded.m on the MATLAB path, or, to use metadata.xlsx instead, replace tbl = metadata_embedded(); in both scripts with:
tbl = readtable(metadataFile);
tbl.SpecimenID = cellstr(string(tbl.SpecimenID));
tbl.Configuration = cellstr(string(tbl.Configuration));
Use one metadata row per specimen. Match identifiers and filenames exactly, including extensions. Use numeric cells for loads, cycles, and damage.
Metadata field	What to enter
SpecimenID / Configuration	Specimen folder name and configuration folder name, respectively.
TotalCyclesToFailure	Observed total cycles to failure (a positive number).
LoadLevel1, LoadLevel2, …	Load for each block. Include headers through numLoadLevels (13 by default).
CyclesApplied1, Damage1, …	Actual cycles applied and damage descriptor for each block.
ImagePath1_1, ImagePath1_2, …	Filenames for block 1. Use ImagePath2_1, etc., for later blocks.
Phase I: Train the source model
3. Set training options and validation specimens
Open PhaseI_Train.m. Keep backboneName = 'vgg16' for transfer to Phase II. For the original run, keep rng(42,'twister') and the following defaults. For a new run, edit metaDropProb near the top and the optimizer settings in STEP 5: Train.
Setting	Phase I default
Metadata dropout	metaDropProb = 0.4: a 40% chance of zeroing the entire metadata vector during training.
Optimizer and learning rate	Adam; InitialLearnRate = 1e-3; no learning-rate decay.
Epochs and batch size	MaxEpochs = 35; MiniBatchSize = 32.
Regularization	L2Regularization = 1e-5.
Validation and early stopping	ValidationFrequency = 50 iterations; ValidationPatience = 8 checks without improvement.
In STEP 2: Split Data, edit valSpecs to name your held-out specimens. The supplied Phase I example uses:
valSpecs = ["1row_Spec3","2row_Spec2","4row_Spec5"];
4. Choose training specimens, run, and save the checkpoint
In the same section, edit trainSpecs to choose the specimens for training. Keep every thermogram from a specimen in the same split. The supplied 12 training specimens are:
trainSpecs = [ ...
    "1row_Spec1","1row_Spec2","1row_Spec4","1row_Spec5", ...
    "2row_Spec1","2row_Spec3","2row_Spec4","2row_Spec5", ...
    "4row_Spec1","4row_Spec2","4row_Spec3","4row_Spec4"];
In STEP 5: Train, add the save line directly below the existing trainNetwork call. This creates the checkpoint that Phase II needs:
[net, trainInfo] = trainNetwork(trainDS, lgraph, options);
save('trainedNet_mixedSource.mat','net','-v7.3');
If your dataset has fewer than 700 images, change previewIdx to 1 or skip the optional preview block. Then click Run in MATLAB. If a specimen or image is missing from the output, check the folder names, metadata entries, and filenames; the scripts skip files they cannot find.
Phase I monitors validation with metadata. For the zero-metadata results on the same valSpecs, use the strict image-only plot and r2ImageOnly / mseImageOnly. Calculate image-level MAE and RMSE from the same predictions if needed:
phaseI_MAE  = mean(abs(predImgFrac(:) - trueImgFrac(:)));
phaseI_RMSE = sqrt(mseImageOnly);
Phase II: Fine-tune and evaluate with zero metadata
1. Keep the Phase I training specimens
Open PhaseII_FineTune.m from the same MATLAB folder. Copy trainSpecs exactly from the Phase I run and retain the same configuration encoding. Confirm that trainedNet_mixedSource.mat is in the Current Folder and contains the variable net. The transfer script loads this network and replaces its final regression head before fine-tuning.
2. Change the evaluation specimens
In TRAIN / VAL SPLIT, change valSpecs to the specimens you want to evaluate. For example, the supplied script evaluates two joints with barely visible impact damage (BVID):
valSpecs = ["2row_BVID","4row_BVID"];
Put the new specimens’ folders and metadata in place before running. Keep these IDs out of trainSpecs. Phase II uses valSpecs only for evaluation after fine-tuning.
3. Fine-tune and read the results
Keep metaDropProb = 1 so all six metadata inputs are zero for every training thermogram. The final evaluation also supplies a fixed zero metadata vector. In TRAIN (TRANSFER), the supplied settings are Adam, an initial learning rate of 3e-4, 35 epochs, and a mini-batch size of 32. The script leaves L2 regularization at the MATLAB default and does not use validation-based early stopping.
Click Run. The script saves netTransfer as trainedNet_alltoBVID.mat and plots predicted versus true RLF by specimen with a dashed identity line (y = x). For a different evaluation set, update the BVID-specific plot and console labels, and use a new output filename if you want to keep an earlier checkpoint.
Read the thermogram count and the pooled MAE and RMSE in the Command Window, or use overallMAE and overallRMSE in the Workspace. If the true RLF values vary across the evaluation set, calculate pooled R² from the same Phase II predictions:
phaseII_R2 = 1 - sum((allPredVals - allTrueVals).^2) / ...
                sum((allTrueVals - mean(allTrueVals)).^2);
Image-level and load-block results
The supplied plots and metrics use one prediction per thermogram. All thermograms in a block share the RLF target calculated from cycles applied before that block. To report block-level metrics, average predictions within each specimen and block, then score the averages against the corresponding block targets.
