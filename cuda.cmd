#!/bin/bash
#PBS -e errorfile.err
#PBS -o logfile.log
#PBS -l select=1:ncpus=1:ngpus=1
#PBS -l mem=16gb
#PBS -q gpuq
tpdir=`echo $PBS_JOBID | cut -f 1 -d .`
tempdir=$HOME/scratch/job$tpdir
mkdir -p $tempdir
cd $tempdir
cp -R $PBS_O_WORKDIR/* .
make
./sen.out -v -t a LARGE-instances/LARGE-instances-vrp/1.vrp LARGE-instances/LARGE-instances-sol/1.sol out.sol out.vrp 0 500 20 > sen1.log
./sen.out -v -t d out.sol out.vrp out1.sol out1.vrp 100 > sen2.log
./d-cvrp.out -v -t LARGE-instances/LARGE-instances-vrp/1.vrp LARGE-instances/LARGE-instances-sol/1.sol out.sol out.vrp in.txt > d-cvrp.log
./d-cvrp-profiling.out -v -t LARGE-instances/LARGE-instances-vrp/1.vrp LARGE-instances/LARGE-instances-sol/1.sol out.sol out.vrp in.txt > d-cvrp-profiling.log

mv * $PBS_O_WORKDIR/.
cd ..
rm -rf $tempdir