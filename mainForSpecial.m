function [ output_args ] = mainForSpecial( str,array_const)
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here
    str = deblank(str);
    array = regexp(str, ',', 'split');
    constraints = sym(zeros(length(array),1));
    for i = 1 : 5
        if isempty(strfind(array{i},'fix'))
            constraints(i) = array{i};
        else
            pat = 'x[0-9] - [0-9]*\*fix\(\(\(x[0-9]\+[0-9]*\)'
            m = regexpi(array{i},pat,'match')
        end
    end
    
%     subs(-1*constraints(5),'x1','540')
%     x0 = 500;
%     x = sym('x',[1,3]); 
%     lb = [0]
%     ub = [10000]
%     [x,fval] = fmincon(@(x)myFun1(x,constraints(5)),x0,[],[],[],[],lb,ub)
%     [x,fval] = fmincon(@(x)myFun1(x,-1*constraints(5)),x0,[],[],[],[],lb,ub)
% end

